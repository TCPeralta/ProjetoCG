struct Matrix {
  vertex: mat4x4<f32>,
}
@group(1) @binding(0) var<storage, read> matrix: array<Matrix>;

struct Global {
  projection: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> global: Global;

@group(2) @binding(0) var environment_texture: texture_cube<f32>;
@group(2) @binding(1) var environment_sampler: sampler;

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) dir: vec3<f32>,
}

@vertex
fn vs_main (@builtin(instance_index) instance_index: u32,
            @location(0) pos: vec3<f32>) -> VertexOutput {
  var out: VertexOutput;
  out.dir = pos;
  out.position = global.projection * (matrix[instance_index].vertex * vec4<f32>(pos, 1.0));
  return out;
}

@fragment
fn fs_main (in: VertexOutput) -> @location(0) vec4<f32> {
  // Troca de sinal em z: mundo dextrogiro, textura cube levogira.
  return textureSample(environment_texture, environment_sampler,
                       in.dir * vec3<f32>(1.0, 1.0, -1.0));
}
