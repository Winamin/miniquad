/// One std430 array element. Both its address and stride are 16-byte aligned.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuadVector<T>(pub [T; 4]);

/// Four equally sized SoA streams. Objects contain RGBA, texture slot and two
/// reserved words. Texture slots are local to the table bound for a draw range.
#[derive(Default)]
pub struct QuadStreams {
    pub corners01: Vec<QuadVector<f32>>,
    pub corners23: Vec<QuadVector<f32>>,
    pub uv: Vec<QuadVector<f32>>,
    pub objects: Vec<QuadVector<u32>>,
}

impl QuadStreams {
    pub fn len(&self) -> usize {
        self.objects.len()
    }

    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    pub fn clear(&mut self) {
        self.corners01.clear();
        self.corners23.clear();
        self.uv.clear();
        self.objects.clear();
    }

    pub fn append(&mut self, source: &Self) {
        self.corners01.extend_from_slice(&source.corners01);
        self.corners23.extend_from_slice(&source.corners23);
        self.uv.extend_from_slice(&source.uv);
        self.objects.extend_from_slice(&source.objects);
    }

    pub fn push(&mut self, xy: [[f32; 2]; 4], uv: [f32; 4], rgba: u32, texture: u32) {
        self.corners01
            .push(QuadVector([xy[0][0], xy[0][1], xy[1][0], xy[1][1]]));
        self.corners23
            .push(QuadVector([xy[2][0], xy[2][1], xy[3][0], xy[3][1]]));
        self.uv.push(QuadVector(uv));
        self.objects.push(QuadVector([rgba, texture, 0, 0]));
    }
}

const _: () = assert!(std::mem::align_of::<QuadVector<f32>>() == 16);
const _: () = assert!(std::mem::size_of::<QuadVector<f32>>() == 16);
const _: () = assert!(std::mem::align_of::<QuadVector<u32>>() == 16);
const _: () = assert!(std::mem::size_of::<QuadVector<u32>>() == 16);
