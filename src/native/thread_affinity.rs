use std::io;

#[derive(Clone, Copy)]
pub struct Cpu {
    index: usize,
    #[cfg(windows)]
    group: u16,
}

impl Cpu {
    pub fn logical_index(self) -> usize {
        #[cfg(windows)]
        {
            usize::from(self.group) * usize::BITS as usize + self.index
        }
        #[cfg(not(windows))]
        self.index
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
pub use unix::CpuAffinity;

#[cfg(any(target_os = "linux", target_os = "android"))]
mod unix {
    use super::{io, Cpu};
    use std::mem;

    #[derive(Clone, Copy)]
    pub struct CpuAffinity(libc::cpu_set_t);

    impl CpuAffinity {
        pub fn current() -> io::Result<Self> {
            let mut mask = unsafe { mem::zeroed() };
            if unsafe { libc::sched_getaffinity(0, mem::size_of::<libc::cpu_set_t>(), &mut mask) }
                != 0
            {
                return Err(io::Error::last_os_error());
            }
            Ok(Self(mask))
        }

        pub fn cpu_count(&self) -> usize {
            unsafe { libc::CPU_COUNT(&self.0) as usize }
        }

        pub fn cpu_from_end(&self, skip: usize) -> Option<Cpu> {
            (0..libc::CPU_SETSIZE as usize)
                .rev()
                .filter(|&index| unsafe { libc::CPU_ISSET(index, &self.0) })
                .nth(skip)
                .map(|index| Cpu { index })
        }

        pub fn restore_current(&self) -> io::Result<()> {
            if unsafe { libc::sched_setaffinity(0, mem::size_of::<libc::cpu_set_t>(), &self.0) }
                != 0
            {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
    }

    impl Cpu {
        pub fn pin_current(self) -> io::Result<()> {
            let mut mask = unsafe { mem::zeroed() };
            unsafe { libc::CPU_SET(self.index, &mut mask) };
            CpuAffinity(mask).restore_current()
        }
    }
}

#[cfg(windows)]
pub use windows::CpuAffinity;

#[cfg(windows)]
mod windows {
    use super::{io, Cpu};
    use std::{mem, ptr};
    use winapi::um::{
        processthreadsapi::{GetCurrentProcess, GetCurrentThread},
        processtopologyapi::{GetProcessGroupAffinity, SetThreadGroupAffinity},
        sysinfoapi::GetLogicalProcessorInformationEx,
        winbase::{GetActiveProcessorGroupCount, GetProcessAffinityMask},
        winnt::{
            RelationGroup, GROUP_AFFINITY, PROCESSOR_GROUP_INFO,
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
        },
    };

    pub struct CpuAffinity(Vec<Cpu>);

    impl CpuAffinity {
        pub fn current() -> io::Result<Self> {
            let process = unsafe { GetCurrentProcess() };
            let mut group_count = unsafe { GetActiveProcessorGroupCount() };
            let mut groups = vec![0; usize::from(group_count)];
            if unsafe { GetProcessGroupAffinity(process, &mut group_count, groups.as_mut_ptr()) }
                == 0
            {
                return Err(io::Error::last_os_error());
            }
            groups.truncate(usize::from(group_count));
            if let [group] = groups.as_slice() {
                let (mut allowed, mut system) = (0, 0);
                if unsafe { GetProcessAffinityMask(process, &mut allowed, &mut system) } != 0
                    && allowed != 0
                {
                    return Ok(Self(cpus_in_group(*group, allowed).collect()));
                }
            }
            groups.sort_unstable();
            let masks = active_group_masks()?;
            Ok(Self(
                groups
                    .into_iter()
                    .filter_map(|group| masks.get(usize::from(group)).map(|&mask| (group, mask)))
                    .flat_map(|(group, mask)| cpus_in_group(group, mask))
                    .collect(),
            ))
        }

        pub fn cpu_count(&self) -> usize {
            self.0.len()
        }

        pub fn cpu_from_end(&self, skip: usize) -> Option<Cpu> {
            self.0.iter().rev().nth(skip).copied()
        }
    }

    impl Cpu {
        pub fn pin_current(self) -> io::Result<()> {
            let affinity = GROUP_AFFINITY {
                Mask: 1usize << self.index,
                Group: self.group,
                Reserved: [0; 3],
            };
            if unsafe { SetThreadGroupAffinity(GetCurrentThread(), &affinity, ptr::null_mut()) }
                == 0
            {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
    }

    fn cpus_in_group(group: u16, mask: usize) -> impl Iterator<Item = Cpu> {
        (0..usize::BITS as usize)
            .filter(move |&index| mask & (1usize << index) != 0)
            .map(move |index| Cpu { index, group })
    }

    fn active_group_masks() -> io::Result<Vec<usize>> {
        let mut bytes = 0;
        unsafe { GetLogicalProcessorInformationEx(RelationGroup, ptr::null_mut(), &mut bytes) };
        let size = mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
        if (bytes as usize) < size {
            return Err(io::Error::last_os_error());
        }
        let mut storage = vec![
            unsafe { mem::zeroed::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>() };
            (bytes as usize - 1) / size + 1
        ];
        if unsafe {
            GetLogicalProcessorInformationEx(RelationGroup, storage.as_mut_ptr().cast(), &mut bytes)
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        // GroupInfo is a variable-length Windows array despite its one-entry Rust binding.
        let record = &storage[0];
        let record_size = record.Size as usize;
        if record.Relationship != RelationGroup || record_size > bytes as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid processor group record",
            ));
        }
        let group = unsafe { record.u.Group() };
        let offset = group.GroupInfo.as_ptr() as usize - storage.as_ptr() as usize;
        let count = usize::from(group.ActiveGroupCount);
        if count * mem::size_of::<PROCESSOR_GROUP_INFO>() > record_size.saturating_sub(offset) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid processor groups",
            ));
        }
        let info = unsafe {
            storage
                .as_ptr()
                .cast::<u8>()
                .add(offset)
                .cast::<PROCESSOR_GROUP_INFO>()
        };
        let groups = unsafe { std::slice::from_raw_parts(info, count) };
        Ok(groups
            .iter()
            .map(|group| group.ActiveProcessorMask)
            .collect())
    }
}
