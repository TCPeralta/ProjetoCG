const flip = vec3<f32>(1.0, 1.0, -1.0);

struct Matrix {
  vertex: mat4x4<f32>,
  normal: mat4x4<f32>,
}
@group(1) @binding(0) var<storage, read> matrix: array<Matrix>;

struct Global {
  projection: mat4x4<f32>,
  light_ambient: vec3<f32>,
  light_diffuse: vec3<f32>,
  light_specular: vec3<f32>,
  light_position: vec4<f32>,
  camera_position: vec4<f32>,
}
@group(0) @binding(0) var<uniform> global: Global;

struct Material {
  base_color: vec3<f32>,
  opacity: f32,
  specular_color: vec3<f32>,
  shininess: f32,
}
@group(2) @binding(0) var<uniform> material: Material;

@group(3) @binding(0) var environment_texture: texture_cube<f32>;
@group(3) @binding(1) var environment_sampler: sampler;

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) normal: vec3<f32>,
  @location(1) view: vec3<f32>,
  @location(2) light: vec3<f32>,
}

@vertex
fn vs_main (@builtin(instance_index) instance_index: u32,
            @location(0) coord: vec3<f32>,
            @location(1) normal: vec3<f32>) -> VertexOutput {
  let m = matrix[instance_index];
  var out: VertexOutput;
  let p = m.vertex * vec4<f32>(coord, 1.0);
  out.normal = normalize((m.normal * vec4<f32>(normal, 0.0)).xyz);
  out.view = normalize(global.camera_position.xyz - p.xyz);
  out.light = normalize(global.light_position.xyz - p.xyz);
  out.position = global.projection * p;
  return out;
}

@fragment
fn fs_main (in: VertexOutput) -> @location(0) vec4<f32> {
  let normal = normalize(in.normal);
  let view = normalize(in.view);
  let light = normalize(in.light);

  // Reflexao do ambiente no espaco do mundo (com troca de sinal em z)
  let dir = reflect(-view, normal) * flip;
  let env = textureSample(environment_texture, environment_sampler, dir).rgb;

  var spec = vec3<f32>(0.0);
  let ndotl = dot(normal, light);
  if (ndotl > 0.0) {
    let refl = normalize(reflect(-light, normal));
    spec = material.specular_color * global.light_specular *
           pow(max(0.0, dot(refl, view)), material.shininess);
  }

  // Fresnel de Schlick para metal (F0 = base_color, sem difusa)
  let ndotv = max(dot(normal, view), 0.0);
  let f0 = material.base_color;
  let F = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - ndotv, 5.0);
  let color = F * (env + spec);
  return vec4<f32>(color, material.opacity);
}
