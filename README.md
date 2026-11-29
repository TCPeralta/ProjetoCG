# ProjetoCG - Projeto 3 (INF1761)

Cena 3D em Python/WebGPU com:
- **Amostragem Múltipla (MSAA 4x)** (tecla `M` alterna 4x / 1x)
- **Animação da Luminária (Luxor)** com novo movimento: salto *à la* bailarina com giro de 360° (teclas `Espaço` / `B`)
- **Shadow Mapping com filtro PCF** (tecla `P` alterna off / 3x3 / 5x5 / 7x7)
- **Skybox e Reflexão de Ambiente (Cube Map)** com Fresnel metálico

## Como executar
```powershell
python python/proj3/main_proj3.py
```

## Controles
- **Arrastar mouse:** girar câmera (Arcball)
- **Seta Baixo / Cima:** abaixar / levantar luminária
- **Seta Direita / Esquerda:** pular para frente / trás (com a luminária abaixada)
- **Shift + Seta Direita / Esquerda:** girar cabeça da luminária
- **Espaço ou B:** salto *à la* bailarina (com a luminária abaixada)
- **M:** alternar MSAA (4x / 1x)
- **P:** alternar raio do PCF (off / 3x3 / 5x5 / 7x7)
- **Q:** sair
