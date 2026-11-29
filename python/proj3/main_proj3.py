from __future__ import annotations

import os
import sys
import time
from typing import Any

# Garante que os modulos do framework (..) e caminhos relativos (../../) funcionem
# independentemente da pasta de onde o script for executado.
_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)
sys.path.insert(0, os.path.dirname(_HERE))

import graphics_math as gm
import wgpu
from rendercanvas.glfw import RenderCanvas, loop

from algorithm import Algorithm
from camera3d import Camera3D
from cube import Cube
from framebuffer import Framebuffer
from luxor.luxor import Luxor
from node import Node
from phongmaterial import PhongMaterial
from pipeline import Pipeline
from pointlight import PointLight
from sampler import Sampler
from scene import Scene
from shader import Shader
from skybox import SkyBox, SkyBoxTransform
from sphere import Sphere
from texcube import TexCube
from texdepth import TexDepth
from textureset import TextureSet
from transform import Transform

# --- Configuracoes principais ---
SHADOW_DIM = 1024
PCF_RADII = (0, 1, 2, 3)         # 0: sem filtro, 1: 3x3, 2: 5x5, 3: 7x7
PCF_SLOPE_BIASES = (2.0, 3.0, 5.0, 7.0)  # bias proporcional ao raio do PCF

canvas: RenderCanvas
device: wgpu.GPUDevice
context: Any
target_format: str
algorithm: Algorithm

camera: Camera3D
shadow_camera: Camera3D
scene: Scene
shadow_scene: Scene
world_node: Node
env_node: Node
luxor_engine: Any

shader_scene: Shader
shader_env: Shader
shader_sky: Shader
shader_sm: Shader

pipelines_scene: dict[int, Pipeline] = {}
pipelines_env: dict[int, Pipeline] = {}
pipelines_sky: dict[int, Pipeline] = {}
pipelines_sm: list[Pipeline] = []

smap: TexDepth
shadow_fb: Framebuffer

msaa_count: int = 4
pcf_index: int = 2               # comeca com PCF 5x5 (r = 2)

# Texturas auxiliares da passada principal (recriadas ao redimensionar ou trocar MSAA)
_msaa_tex: wgpu.GPUTexture | None = None
_msaa_view: wgpu.GPUTextureView | None = None
_depth_tex: wgpu.GPUTexture | None = None
_depth_view: wgpu.GPUTextureView | None = None
_attach_key: tuple[int, int, int] | None = None

# Relogio da animacao e contador de FPS
last_t: float = 0.0
fps_t0: float = 0.0
fps_frames: int = 0


def ensure_main_attachments (width: int, height: int) -> None:
  """Garante texturas de cor (MSAA) e profundidade com o mesmo sample_count do pipeline."""
  global _msaa_tex, _msaa_view, _depth_tex, _depth_view, _attach_key
  key = (width, height, msaa_count)
  if _attach_key == key:
    return
  if _msaa_tex is not None:
    _msaa_tex.destroy()
    _msaa_tex = None
    _msaa_view = None
  if _depth_tex is not None:
    _depth_tex.destroy()

  if msaa_count > 1:
    _msaa_tex = device.create_texture(
      size=(width, height, 1),
      format=target_format,
      usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
      sample_count=msaa_count,
    )
    _msaa_view = _msaa_tex.create_view()

  _depth_tex = device.create_texture(
    size=(width, height, 1),
    format="depth24plus",
    usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
    sample_count=msaa_count,
  )
  _depth_view = _depth_tex.create_view()
  _attach_key = key


def initialize (dev: wgpu.GPUDevice, fmt: str) -> None:
  global camera, shadow_camera, scene, shadow_scene, world_node, env_node, luxor_engine
  global shader_scene, shader_env, shader_sky, shader_sm, smap, shadow_fb

  # 1. Camera principal com Arcball (altura baixa para enquadrar o horizonte do skybox)
  camera = Camera3D(5.0, 2.7, 7.8)
  camera.set_center(0.0, 1.4, 0.0)
  camera.set_z_planes(0.1, 100.0)
  arcball = camera.create_arcball()
  arcball.attach(canvas)

  # 2. Luz pontual alinhada a direcao do sol em skybox.jpg (-0.30, 1.00, 0.55)
  #    para manter coerencia entre o reflexo especular e o sol da textura cube.
  light_pos = gm.vec3(-3.0, 10.0, 5.5)
  light = PointLight(light_pos[0], light_pos[1], light_pos[2], space="world")
  light.set_ambient(0.25, 0.25, 0.25)
  light.set_diffuse(0.85, 0.85, 0.85)
  light.set_specular(1.0, 1.0, 1.0)

  shadow_camera = Camera3D(light_pos[0], light_pos[1], light_pos[2])
  shadow_camera.set_center(0.0, 0.8, 0.0)
  shadow_camera.set_up_dir(0.0, 1.0, 0.0)
  shadow_camera.set_angle(65.0)
  shadow_camera.set_z_planes(2.0, 26.0)

  # Matriz projetiva do mapa de sombra: M = B * Pl * Vl
  b_translate = gm.translate(gm.mat4(1.0), gm.vec3(0.5, 0.5, 0.0))
  b_scale = gm.scale(gm.mat4(1.0), gm.vec3(0.5, -0.5, 1.0))
  shadow_matrix = (
    b_translate @ b_scale
    @ shadow_camera.get_proj_matrix((1, 1))
    @ shadow_camera.get_view_matrix()
  )

  # 3. Texturas: mapa de sombra (TexDepth) e mapa de ambiente (TexCube)
  smap = TexDepth(dev, "shadow_texture", SHADOW_DIM, SHADOW_DIM)
  shadow_sampler = Sampler(
    dev, "shadow_sampler",
    address_mode_u="clamp-to-edge",
    address_mode_v="clamp-to-edge",
    compare="less-equal",
  )
  shadow_set = TextureSet([smap, shadow_sampler])

  sky_tex = TexCube(dev, "environment_texture", "../../images/skybox.jpg")
  sky_sampler = Sampler(dev, "environment_sampler")
  sky_set = TextureSet([sky_tex, sky_sampler])

  # 4. Shaders
  vbuf_pos_norm = [
    {"array_stride": 3 * 4, "step_mode": "vertex",
     "attributes": [{"format": "float32x3", "offset": 0, "var_name": "coord"}]},
    {"array_stride": 3 * 4, "step_mode": "vertex",
     "attributes": [{"format": "float32x3", "offset": 0, "var_name": "normal"}]},
  ]

  shader_sm = Shader(dev, "../../shaders/proj3/shadow_map.wgsl", space="world")
  shader_sm.set_vertex_buffers([
    {"array_stride": 3 * 4, "step_mode": "vertex",
     "attributes": [{"format": "float32x3", "offset": 0, "var_name": "coord"}]},
  ])

  shader_scene = Shader(dev, "../../shaders/proj3/scene_shadow.wgsl", light=light, space="world")
  shader_scene.set_vertex_buffers(vbuf_pos_norm)
  shader_scene.set_value("shadow_matrix", shadow_matrix)
  shader_scene.set_value("pcf", float(PCF_RADII[pcf_index]))
  shader_scene.add_texture_set(shadow_set)

  shader_env = Shader(dev, "../../shaders/proj3/env_reflect.wgsl", light=light, space="world")
  shader_env.set_vertex_buffers(vbuf_pos_norm)
  shader_env.add_texture_set(sky_set)

  shader_sky = Shader(dev, "../../shaders/proj3/skybox.wgsl", space="world")
  shader_sky.set_vertex_buffers([
    {"array_stride": 3 * 4, "step_mode": "vertex",
     "attributes": [{"format": "float32x3", "offset": 0, "var_name": "pos"}]},
  ])
  shader_sky.add_texture_set(sky_set)

  # 5. Pipelines (1x e 4x MSAA para alternar com tecla M; bias por raio PCF)
  for count in (1, 4):
    pipelines_scene[count] = Pipeline(
      shader_scene, fmt,
      primitive={"cull_mode": "back"},
      multisample={"count": count},
    )
    pipelines_env[count] = Pipeline(
      shader_env, fmt,
      primitive={"cull_mode": "back"},
      multisample={"count": count},
    )
    pipelines_sky[count] = Pipeline(
      shader_sky, fmt,
      depth_stencil={"depth_write_enabled": False},
      multisample={"count": count},
    )

  for slope in PCF_SLOPE_BIASES:
    pipelines_sm.append(Pipeline(
      shader_sm, None,
      primitive={"cull_mode": "back"},
      depth_stencil={
        "format": "depth32float",
        "depth_bias": 1,
        "depth_bias_slope_scale": slope,
      },
    ))

  shadow_fb = Framebuffer([], {
    "view": smap.resource,
    "depth_clear_value": 1.0,
    "depth_load_op": "clear",
    "depth_store_op": "store",
  })

  # 6. Materiais e formas
  mat_floor = PhongMaterial(0.78, 0.78, 0.80)
  mat_floor.set_specular(0.15, 0.15, 0.15)
  mat_floor.set_shininess(16.0)

  mat_blue = PhongMaterial(0.15, 0.35, 0.85)
  mat_green = PhongMaterial(0.20, 0.65, 0.30)
  mat_orange = PhongMaterial(0.90, 0.45, 0.15)

  # Materiais metalicos para reflexao de ambiente (F0 = base_color)
  mat_chrome = PhongMaterial(0.95, 0.95, 0.95)
  mat_chrome.set_shininess(128.0)
  mat_gold = PhongMaterial(1.00, 0.78, 0.34)
  mat_gold.set_shininess(96.0)

  for m in (mat_floor, mat_blue, mat_green, mat_orange):
    shader_scene.add_material(m)
  for m in (mat_chrome, mat_gold):
    shader_env.add_material(m)

  cube = Cube(dev)
  sphere = Sphere(dev)
  skybox = SkyBox(dev)

  # Luminaria articulada (Luxor)
  luxor = Luxor(dev)
  for m in luxor.get_materials():
    shader_scene.add_material(m)
  luxor_engine = luxor.get_engine()

  # 7. Transformacoes dos objetos da cena
  trf_floor = Transform()
  trf_floor.scale(14.0, 0.4, 14.0)
  trf_floor.translate(0.0, -1.0, 0.0)     # topo em y = 0.0

  trf_luxor = Transform()
  trf_luxor.translate(0.0, 0.0, -1.2)
  trf_luxor.scale(0.035, 0.035, 0.035)

  trf_cube_blue = Transform()
  trf_cube_blue.translate(-2.8, 0.0, 1.2)
  trf_cube_blue.rotate(25.0, 0.0, 1.0, 0.0)
  trf_cube_blue.scale(1.2, 1.2, 1.2)

  trf_cube_green = Transform()
  trf_cube_green.translate(2.9, 0.0, -2.0)
  trf_cube_green.rotate(-20.0, 0.0, 1.0, 0.0)
  trf_cube_green.scale(1.1, 1.6, 1.1)

  trf_sphere_orange = Transform()
  trf_sphere_orange.translate(-2.5, 0.7, -2.2)
  trf_sphere_orange.scale(0.7, 0.7, 0.7)

  trf_sphere_chrome = Transform()
  trf_sphere_chrome.translate(2.8, 0.9, 1.8)
  trf_sphere_chrome.scale(0.9, 0.9, 0.9)

  trf_sphere_gold = Transform()
  trf_sphere_gold.translate(-1.9, 0.65, 2.7)
  trf_sphere_gold.scale(0.65, 0.65, 0.65)

  # 8. Grafo de cena:
  # env_node fica dentro de world_node para projetar sombra na Passada 1
  # e usar reflexao de ambiente (pipeline_env) na Passada 2.
  env_node = Node(
    pipelines_env[msaa_count],
    apps=[sky_set],
    nodes=[
      Node(None, trf_sphere_chrome, [mat_chrome], [sphere]),
      Node(None, trf_sphere_gold, [mat_gold], [sphere]),
    ],
  )

  world_node = Node(
    pipelines_scene[msaa_count],
    apps=[shadow_set],
    nodes=[
      Node(None, trf_floor, [mat_floor], [cube]),
      Node(None, trf_cube_blue, [mat_blue], [cube]),
      Node(None, trf_cube_green, [mat_green], [cube]),
      Node(None, trf_sphere_orange, [mat_orange], [sphere]),
      Node(None, trf_luxor, nodes=[luxor.get_node()]),
      env_node,
    ],
  )

  sky_node = Node(pipelines_sky[msaa_count], SkyBoxTransform(), [sky_set], [skybox])

  root = Node(None, nodes=[sky_node, world_node])
  scene = Scene(root)
  scene.add_engine(luxor_engine)
  shadow_scene = Scene(world_node)


def draw () -> None:
  global last_t, fps_t0, fps_frames

  now = time.perf_counter()
  dt = min(now - last_t, 0.05) if last_t > 0.0 else 0.0
  last_t = now
  scene.update(dt)

  # Passada 1: mapa de sombra visto da luz (sem skybox)
  world_node.set_pipeline(pipelines_sm[pcf_index])
  env_node.set_pipeline(None)
  algorithm.render_pass(shadow_fb, shadow_scene, shadow_camera)

  # Passada 2: cena pela camera (com skybox, PCF, reflexao de ambiente e MSAA)
  target_texture = context.get_current_texture()
  ensure_main_attachments(target_texture.width, target_texture.height)

  if msaa_count > 1:
    color_att = {
      "view": _msaa_view,
      "resolve_target": target_texture.create_view(),
      "clear_value": (0.1, 0.1, 0.15, 1.0),
      "load_op": "clear",
      "store_op": "store",
    }
  else:
    color_att = {
      "view": target_texture.create_view(),
      "clear_value": (0.1, 0.1, 0.15, 1.0),
      "load_op": "clear",
      "store_op": "store",
    }

  main_fb = Framebuffer([color_att], {
    "view": _depth_view,
    "depth_clear_value": 1.0,
    "depth_load_op": "clear",
    "depth_store_op": "store",
  })

  scene.get_root().nodes[0].set_pipeline(pipelines_sky[msaa_count])
  world_node.set_pipeline(pipelines_scene[msaa_count])
  env_node.set_pipeline(pipelines_env[msaa_count])
  algorithm.render_pass(main_fb, scene, camera)

  # Atualiza FPS no titulo da janela para facilitar analise de desempenho
  fps_frames += 1
  if now - fps_t0 >= 0.5:
    fps = fps_frames / (now - fps_t0)
    ms = 1000.0 / fps if fps > 0 else 0.0
    r = PCF_RADII[pcf_index]
    pcf_label = f"{2 * r + 1}x{2 * r + 1}" if r > 0 else "off"
    canvas.set_title(
      f"Projeto 3 - Luxor | MSAA: {msaa_count}x (M) | PCF: {pcf_label} (P) | {fps:.1f} FPS ({ms:.2f} ms)"
    )
    fps_t0 = now
    fps_frames = 0


def on_key (event: Any) -> None:
  global msaa_count, pcf_index
  key = event["key"]
  shift = "Shift" in event.get("modifiers", ())

  if key == "q":
    canvas.close()
  elif key == "ArrowUp":
    luxor_engine.stand_up()
  elif key == "ArrowDown":
    luxor_engine.stand_down()
  elif key == "ArrowRight":
    luxor_engine.turn_head(-5.0) if shift else luxor_engine.jump_forward()
  elif key == "ArrowLeft":
    luxor_engine.turn_head(5.0) if shift else luxor_engine.jump_backward()
  elif key in (" ", "b", "B"):
    luxor_engine.jump_ballerina()
  elif key in ("m", "M"):
    msaa_count = 1 if msaa_count == 4 else 4
  elif key in ("p", "P"):
    pcf_index = (pcf_index + 1) % len(PCF_RADII)
    shader_scene.set_value("pcf", float(PCF_RADII[pcf_index]))


def main () -> None:
  global canvas, device, context, target_format, algorithm, last_t, fps_t0

  print("Controles:")
  print("  Mouse (arrastar): girar camera (Arcball)")
  print("  Seta Baixo / Cima: abaixar / levantar luminaria")
  print("  Seta Direita / Esquerda: pular para frente / tras (com luminaria abaixada)")
  print("  Shift + Seta Direita / Esquerda: girar cabeca da luminaria")
  print("  Espaco ou B: salto 'a la bailarina' com giro 360 graus (com luminaria abaixada)")
  print("  M: alternar MSAA (4x / 1x)")
  print("  P: alternar filtro PCF (off / 3x3 / 5x5 / 7x7)")
  print("  Q: sair")

  canvas = RenderCanvas(size=(960, 640), title="Projeto 3 - Luxor", update_mode="continuous", max_fps=60)
  adapter = wgpu.gpu.request_adapter_sync()
  device = adapter.request_device_sync()
  context = canvas.get_context("wgpu")
  target_format = context.get_preferred_format(device.adapter)
  context.configure(device=device, format=target_format)

  algorithm = Algorithm(device)
  initialize(device, target_format)

  last_t = time.perf_counter()
  fps_t0 = last_t
  canvas.add_event_handler(on_key, "key_down")
  canvas.request_draw(draw)
  loop.run()


if __name__ == "__main__":
  main()
