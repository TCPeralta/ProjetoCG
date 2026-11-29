struct Matrix {
  vertex: mat4x4<f32>,
}
@group(1) @binding(0) var<storage, read> matrix: array<Matrix>;

struct Global {
  projection: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> global: Global;

// Passada 1 do shadow mapping: grava apenas a profundidade vista da luz.
@vertex
fn vs_main (@builtin(instance_index) instance_index: u32,
            @location(0) coord: vec3<f32>) -> @builtin(position) vec4<f32> {
  let m = matrix[instance_index];
  return global.projection * (m.vertex * vec4<f32>(coord, 1.0));
}
