"""
╔══════════════════════════════════════════════════════════════╗
║         MAPA DE ATENÇÃO + SENTIMENTOS — Sala de Aula         ║
║                                                              ║
║  Dependências (já instaladas):                               ║
║    pip install opencv-python mediapipe torch torchvision     ║
║                                                              ║
║  Pressione ESC para sair.                                    ║
╚══════════════════════════════════════════════════════════════╝
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import os
import urllib.request
from collections import deque

import torch
import torch.nn as nn
import torchvision.transforms as transforms

# ══════════════════════════════════════════════════════════════
#  MODELO DE EMOÇÕES (MiniXception — leve, roda em CPU)
#  Treinado no dataset FER-2013 (7 emoções)
# ══════════════════════════════════════════════════════════════

EMOCOES = ["raiva", "nojo", "medo", "feliz", "neutro", "triste", "surpreso"]

EMOCAO_INFO = {
    "feliz":    {"label": "Entendeu!",   "cor": (0,   220, 80),  "emoji": ":)"},
    "neutro":   {"label": "Atento",      "cor": (200, 200, 50),  "emoji": ":|"},
    "surpreso": {"label": "Interessado", "cor": (0,   200, 255), "emoji": ":o"},
    "triste":   {"label": "Perdido",     "cor": (180, 80,  80),  "emoji": ":("},
    "medo":     {"label": "Com duvida",  "cor": (100, 100, 220), "emoji": "?"},
    "raiva":    {"label": "Frustrado",   "cor": (50,  50,  220), "emoji": ">:("},
    "nojo":     {"label": "Confuso",     "cor": (100, 180, 220), "emoji": ":/"},
}

# Modelo MiniXception simplificado
class DepthwiseSepConv(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(c_in, c_in,  3, stride=stride, padding=1, groups=c_in, bias=False)
        self.pw = nn.Conv2d(c_in, c_out, 1, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.ReLU()
    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))

class MiniXception(nn.Module):
    def __init__(self, n_classes=7):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8), nn.ReLU(),
            nn.Conv2d(8, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8), nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            DepthwiseSepConv(8,  16, stride=2),
            DepthwiseSepConv(16, 32, stride=2),
            DepthwiseSepConv(32, 64, stride=2),
            DepthwiseSepConv(64, 128, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(128, n_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


# ── Download dos pesos pré-treinados ─────────────────────────────────────────
PESOS_PATH = "mini_xception_fer.pt"
PESOS_URL  = "https://github.com/oarriaga/face_classification/releases/download/v0.1/fer2013_mini_XCEPTION.102-0.66.hdf5"

# Como não temos os pesos exatos, usamos o detector de faces do OpenCV
# + heurísticas baseadas em landmarks do mediapipe para estimar emoção
# (abordagem sem pesos externos — funciona offline na feira)
USE_TORCH_MODEL = False   # muda para True se tiver pesos compatíveis

# ── Detector de faces (OpenCV Haar — já vem com opencv) ──────────────────────
HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(HAAR_PATH)

# ── Transformações para o modelo torch ───────────────────────────────────────
transform_emocao = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])

model_emocao = MiniXception()
model_emocao.eval()

# ══════════════════════════════════════════════════════════════
#  ESTIMATIVA DE EMOÇÃO POR GEOMETRIA DOS LANDMARKS
#  Sem modelo externo — usa proporções do rosto detectadas
#  pelo mediapipe FaceMesh para inferir emoção
# ══════════════════════════════════════════════════════════════

def estimar_emocao_por_geometria(landmarks, h, w):
    """
    Usa distâncias entre landmarks do rosto para inferir emoção.
    Retorna nome da emoção e confiança (0-1).
    """
    def pt(idx):
        return np.array([landmarks[idx].x * w, landmarks[idx].y * h])

    # ── Boca: abertura vertical e horizontal ─────────────────
    boca_top    = pt(13)   # lábio superior interno
    boca_bot    = pt(14)   # lábio inferior interno
    boca_esq    = pt(61)   # canto esquerdo
    boca_dir    = pt(291)  # canto direito
    boca_h      = np.linalg.norm(boca_top - boca_bot)
    boca_w      = np.linalg.norm(boca_esq - boca_dir)
    boca_ratio  = boca_h / (boca_w + 1e-6)

    # cantos da boca: acima ou abaixo do centro = sorriso ou tristeza
    centro_boca_y  = (boca_esq[1] + boca_dir[1]) / 2
    medio_boca_y   = (boca_top[1] + boca_bot[1]) / 2
    sorriso_delta  = centro_boca_y - medio_boca_y   # positivo = cantos p/ baixo = triste

    # ── Sobrancelhas: distância ao olho ──────────────────────
    sobranc_esq = pt(70)   # sobrancelha esquerda centro
    olho_esq    = pt(159)  # pálpebra superior esquerda
    sobranc_dir = pt(300)
    olho_dir    = pt(386)
    dist_sobranc = (np.linalg.norm(sobranc_esq - olho_esq) +
                    np.linalg.norm(sobranc_dir - olho_dir)) / 2

    # normaliza pela largura do rosto
    rosto_w = np.linalg.norm(pt(234) - pt(454)) + 1e-6
    dist_sobranc_n = dist_sobranc / rosto_w
    boca_h_n       = boca_h / rosto_w

    # ── Regras de classificação ───────────────────────────────
    if boca_ratio > 0.25 and boca_h_n > 0.06:
        return "surpreso", 0.75
    if sorriso_delta < -0.015 * rosto_w and boca_h_n < 0.04:
        return "feliz", 0.80
    if sorriso_delta > 0.010 * rosto_w:
        return "triste", 0.70
    if dist_sobranc_n < 0.08:
        return "raiva", 0.65
    if dist_sobranc_n < 0.11 and boca_h_n < 0.02:
        return "medo", 0.60
    return "neutro", 0.55


# ══════════════════════════════════════════════════════════════
#  MEDIAPIPE FACE LANDMARKER
# ══════════════════════════════════════════════════════════════

MODEL_PATH = "face_landmarker.task"
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "face_landmarker/face_landmarker/float16/latest/face_landmarker.task")

if not os.path.exists(MODEL_PATH):
    print("Baixando face_landmarker.task ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Modelo baixado!")

from mediapipe.tasks.python        import vision
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

options = FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionTaskRunningMode.IMAGE,
    num_faces=6,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_facial_transformation_matrixes=True,
)
face_detector = FaceLandmarker.create_from_options(options)

# ══════════════════════════════════════════════════════════════
#  CONFIGURAÇÕES GERAIS
# ══════════════════════════════════════════════════════════════

LARGURA, ALTURA = 1280, 720
HISTORICO_N     = 10

historico_emocoes = {}
stats_sessao      = {k: 0 for k in EMOCAO_INFO}
total_deteccoes   = 0


def calcular_angulos(matrix):
    mat   = np.array(matrix.data).reshape(4, 4)
    R     = mat[:3, :3]
    pitch = np.degrees(np.arcsin(-R[2, 0]))
    yaw   = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    roll  = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    return yaw, pitch, roll


def classificar_atencao(yaw, pitch):
    if abs(yaw) < 20 and pitch > -25:
        return "ATENTO",    (0, 220, 80)
    elif abs(yaw) < 35:
        return "DISTRAIDO", (0, 180, 255)
    else:
        return "FORA",      (50, 50, 220)


def emocao_suavizada(rosto_id, nova):
    if rosto_id not in historico_emocoes:
        historico_emocoes[rosto_id] = deque(maxlen=HISTORICO_N)
    historico_emocoes[rosto_id].append(nova)
    hist = list(historico_emocoes[rosto_id])
    return max(set(hist), key=hist.count)


def bbox_rosto(landmarks, h, w, margem=20):
    xs = [int(lm.x * w) for lm in landmarks]
    ys = [int(lm.y * h) for lm in landmarks]
    return (max(0, min(xs)-margem), max(0, min(ys)-margem),
            min(w, max(xs)+margem), min(h, max(ys)+margem))


def desenhar_hud(img, stats, total, rostos_frame):
    px, py = LARGURA - 310, 10
    cv2.rectangle(img, (px-10, py), (LARGURA-5, py+420), (20,20,20), cv2.FILLED)
    cv2.rectangle(img, (px-10, py), (LARGURA-5, py+420), (80,80,80), 1)

    cv2.putText(img, "TURMA", (px+80, py+30),
                cv2.FONT_HERSHEY_DUPLEX, 0.9, (200,200,200), 1)
    cv2.putText(img, f"Rostos: {rostos_frame}",
                (px, py+55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160,160,160), 1)
    cv2.line(img, (px-10, py+65), (LARGURA-5, py+65), (60,60,60), 1)

    y = py + 90
    for emocao, info in EMOCAO_INFO.items():
        contagem = stats.get(emocao, 0)
        pct      = int(contagem / total * 100) if total > 0 else 0
        cv2.putText(img, f"{info['emoji']} {info['label']}",
                    (px, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, info["cor"], 1)
        bw = int(pct * 2.0)
        cv2.rectangle(img, (px, y+6),  (px+200, y+18), (50,50,50), cv2.FILLED)
        cv2.rectangle(img, (px, y+6),  (px+bw,  y+18), info["cor"], cv2.FILLED)
        cv2.putText(img, f"{pct}%", (px+205, y+17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)
        y += 44

    cv2.line(img, (px-10, y), (LARGURA-5, y), (60,60,60), 1)

    if total > 0:
        ok  = stats.get("feliz",0) + stats.get("neutro",0) + stats.get("surpreso",0)
        duv = stats.get("medo",0)  + stats.get("triste",0) + stats.get("nojo",0)
        pct_ok  = int(ok  / total * 100)
        pct_duv = int(duv / total * 100)
        cv2.putText(img, f"Compreendendo: {pct_ok}%",
                    (px, y+25), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0,220,80) if pct_ok > 60 else (0,180,255), 2)
        cv2.putText(img, f"Com duvida:    {pct_duv}%",
                    (px, y+50), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (50,50,220) if pct_duv > 30 else (0,180,255), 2)

        sugestao = ""
        if pct_duv > 40:   sugestao = ">> Hora de revisar!"
        elif pct_ok > 70:  sugestao = ">> Turma engajada!"
        elif stats.get("raiva",0)/max(total,1) > 0.3: sugestao = ">> Muita frustracao!"
        if sugestao:
            cv2.putText(img, sugestao, (px, y+78),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,215,255), 2)


# ══════════════════════════════════════════════════════════════
#  LOOP PRINCIPAL
# ══════════════════════════════════════════════════════════════

cap = cv2.VideoCapture(0)
cap.set(3, LARGURA)
cap.set(4, ALTURA)
fps_tempo = time.time()

print("Iniciando... pressione ESC para sair.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]

    ov = frame.copy()
    cv2.rectangle(ov,(0,0),(w,h),(0,0,0),cv2.FILLED)
    frame = cv2.addWeighted(ov, 0.25, frame, 0.75, 0)

    rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results = face_detector.detect(mp_img)

    rostos_frame = len(results.face_landmarks) if results.face_landmarks else 0

    if results.face_landmarks:
        for i, landmarks in enumerate(results.face_landmarks):
            x1, y1, x2, y2 = bbox_rosto(landmarks, h, w)

            # ── ângulos da cabeça ─────────────────────────────
            yaw, pitch, roll = 0, 0, 0
            if (results.facial_transformation_matrixes and
                    i < len(results.facial_transformation_matrixes)):
                yaw, pitch, roll = calcular_angulos(
                    results.facial_transformation_matrixes[i])

            status_atencao, cor_atencao = classificar_atencao(yaw, pitch)

            # ── emoção por geometria dos landmarks ────────────
            emocao_bruta, _ = estimar_emocao_por_geometria(landmarks, h, w)
            emocao_final     = emocao_suavizada(i, emocao_bruta)
            info_emocao      = EMOCAO_INFO.get(emocao_final, EMOCAO_INFO["neutro"])

            # acumula estatísticas
            stats_sessao[emocao_final] = stats_sessao.get(emocao_final, 0) + 1
            total_deteccoes += 1

            # ── desenha ───────────────────────────────────────
            cv2.rectangle(frame, (x1,y1),(x2,y2), cor_atencao, 2)
            cv2.putText(frame, status_atencao,
                        (x1, y1-35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, cor_atencao, 2)
            cv2.putText(frame,
                        f"{info_emocao['emoji']} {info_emocao['label']}",
                        (x1, y1-12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        info_emocao["cor"], 2)
            cv2.putText(frame, f"Y:{yaw:.0f} P:{pitch:.0f}",
                        (x1, y2+16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,150,150), 1)

    desenhar_hud(frame, stats_sessao, total_deteccoes, rostos_frame)

    fps = 1 / (time.time() - fps_tempo + 1e-9)
    fps_tempo = time.time()
    cv2.putText(frame, f"FPS: {fps:.0f}", (10, ALTURA-15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120,120,120), 1)

    cv2.imshow("Mapa de Atencao + Sentimentos", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

# ── Relatório final ───────────────────────────────────────────
print("\n" + "="*45)
print("        RELATÓRIO FINAL DA SESSÃO")
print("="*45)
if total_deteccoes > 0:
    for emocao, info in EMOCAO_INFO.items():
        contagem = stats_sessao.get(emocao, 0)
        pct      = int(contagem / total_deteccoes * 100)
        barra    = "█" * (pct // 5)
        print(f"  {info['label']:<14} {barra:<20} {pct:>3}%")
print("="*45)