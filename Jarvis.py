import sounddevice as sd
import numpy as np
import subprocess, sys, os, json, time, threading, pickle
import pyautogui
import pyperclip
import pygetwindow as gw

SAMPLE_RATE        = 16000
BLOCK_SIZE         = 512
DOUBLE_CLAP_WINDOW = 0.9
CLAP_COOLDOWN      = 0.08
CALIBRATION_FILE   = "clap_profile.pkl"

WAKE_WORDS = ["bora trabalhar", "jarvis, bora trabalhar"]

MODEL_PATH = r"C:\Users\T-GAMER\Jarvis\vosk-model-small-pt-0.3\vosk-model-small-pt-0.3"

from vosk import Model, KaldiRecognizer

model = Model(MODEL_PATH)

# --- FIX: semáforo global que bloqueia clap e voice enquanto listen_and_send está ativo ---
listening_lock = threading.Event()  # setado = alguém está usando o mic exclusivamente

APPS_TO_OPEN = [
    r"C:\Program Files\WindowsApps\Claude_1.1062.0.0_x64__pzs8sxrjxfjjc\app\claude.exe"
]

def open_apps():
    print("\n🚀 JARVIS: Abrindo aplicativos...\n")
    if not APPS_TO_OPEN:
        print("⚠️  Nenhum app configurado em APPS_TO_OPEN!")
        return
    for path in APPS_TO_OPEN:
        if os.path.exists(path):
            subprocess.Popen([path])
            print(f"  ✅ Aberto: {os.path.basename(path)}")
        else:
            print(f"  ❌ Não encontrado: {path}")

def send_prompt_to_claude(text):
    print(f"\n🧠 Enviando para Claude:\n{text}\n")

    # --- 1. Acha a janela ---
    all_windows = gw.getAllTitles()
    claude_wins = [t for t in all_windows if "claude" in t.lower()]
    print(f"  [DEBUG] Janelas encontradas com 'claude': {claude_wins}")

    windows = gw.getWindowsWithTitle("Claude")
    if not windows:
        print("❌ Janela do Claude não encontrada.")
        print("   Títulos disponíveis:", all_windows[:10])
        return

    win = windows[0]
    print(f"  [DEBUG] Usando janela: '{win.title}'")

    # --- 2. Foca a janela de forma agressiva ---
    try:
        win.restore()   # tira do minimizado se estiver
        time.sleep(0.3)
        win.activate()
        time.sleep(0.5)
        win.activate()  # segunda chamada — Electron às vezes ignora a primeira
        time.sleep(0.8)
    except Exception as e:
        print(f"  [DEBUG] Erro ao ativar janela: {e}")

    # --- 3. Clica no centro da janela para garantir foco no campo de texto ---
    try:
        cx = win.left + win.width  // 2
        cy = win.top  + win.height // 2
        print(f"  [DEBUG] Clicando em ({cx}, {cy})")
        pyautogui.click(cx, cy)
        time.sleep(0.5)
    except Exception as e:
        print(f"  [DEBUG] Erro ao clicar: {e}")

    # --- 4. Abre novo chat (Ctrl+N é o atalho padrão do Claude desktop) ---
    print("  [DEBUG] Abrindo novo chat (Ctrl+N)...")
    pyautogui.hotkey("ctrl", "n")
    time.sleep(1.5)  # aguarda a aba nova carregar

    # --- 5. Copia para clipboard e cola ---
    pyperclip.copy(text)
    time.sleep(0.3)
    print("  [DEBUG] Texto no clipboard, tentando Ctrl+V...")
    pyautogui.hotkey("ctrl", "v")
    time.sleep(0.5)

    print("  [DEBUG] Enviando Enter...")
    pyautogui.press("enter")
    print("  ✅ Prompt enviado!")

def extract_features(chunk: np.ndarray) -> dict:
    audio = chunk.flatten().astype(np.float32)
    rms   = float(np.sqrt(np.mean(audio ** 2)))
    fft   = np.abs(np.fft.rfft(audio, n=512))
    freqs = np.fft.rfftfreq(512, d=1.0 / SAMPLE_RATE)

    def band_energy(f_low, f_high):
        mask = (freqs >= f_low) & (freqs < f_high)
        return float(np.mean(fft[mask])) if mask.any() else 0.0

    bands = {
        "low":  band_energy(0,    500),
        "mid":  band_energy(500,  2000),
        "high": band_energy(2000, 5000),
        "air":  band_energy(5000, 8000),
    }

    total    = np.sum(fft) + 1e-9
    centroid = float(np.sum(freqs * fft) / total)
    peak     = float(np.max(np.abs(audio)))
    transient_ratio = peak / (rms + 1e-9)

    return {"rms": rms, "centroid": centroid,
            "transient_ratio": transient_ratio, **bands}

def score_similarity(feat: dict, profile: dict) -> float:
    keys  = ["rms", "centroid", "transient_ratio", "low", "mid", "high", "air"]
    diffs = []
    for k in keys:
        ref   = profile["mean"][k]
        sigma = profile["std"][k] + 1e-9
        diffs.append(abs(feat[k] - ref) / sigma)
    return 1.0 / (1.0 + np.mean(diffs))

def calibrate():
    print("\n🔧 MODO CALIBRAÇÃO")
    print("═" * 45)
    print("Vamos capturar o som das suas palmas para")
    print("criar um perfil espectral personalizado.\n")

    samples = []
    n_claps = 8

    input(f"Pressione ENTER e bata {n_claps} palmas individuais (uma por vez)...\n")

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                        dtype="float32", blocksize=BLOCK_SIZE) as stream:
        for i in range(n_claps):
            print(f"  Palma {i+1}/{n_claps} — bata agora!", end=" ", flush=True)
            time.sleep(0.3)

            best_chunk, best_rms = None, 0.0
            deadline = time.time() + 2.0

            while time.time() < deadline:
                chunk, _ = stream.read(BLOCK_SIZE)
                rms = float(np.sqrt(np.mean(chunk ** 2)))
                if rms > best_rms:
                    best_rms, best_chunk = rms, chunk.copy()

            if best_chunk is not None and best_rms > 0.01:
                samples.append(extract_features(best_chunk))
                print(f"✅ (rms={best_rms:.4f})")
            else:
                print("⚠️  Muito fraco, ignorado.")

    if len(samples) < 3:
        print("\n❌ Amostras insuficientes. Tente novamente.")
        return None

    keys    = list(samples[0].keys())
    profile = {
        "mean": {k: float(np.mean([s[k] for s in samples])) for k in keys},
        "std":  {k: float(np.std( [s[k] for s in samples])) for k in keys},
        "rms_threshold":        float(np.mean([s["rms"] for s in samples])) * 0.4,
        "similarity_threshold": 0.35,
    }

    with open(CALIBRATION_FILE, "wb") as f:
        pickle.dump(profile, f)

    print(f"\n✅ Perfil salvo em '{CALIBRATION_FILE}'")
    print(f"   RMS mínimo: {profile['rms_threshold']:.4f}")
    print(f"   Centroide médio: {profile['mean']['centroid']:.0f} Hz")
    return profile

def load_profile():
    if not os.path.exists(CALIBRATION_FILE):
        return None
    with open(CALIBRATION_FILE, "rb") as f:
        return pickle.load(f)

def listen_and_send_prompt():
    """
    FIX: agora seta o listening_lock para pausar clap_listener e voice_listener,
    abre o mic exclusivamente, captura o prompt e libera o lock ao final.
    """
    print("\n🎧 Pode falar seu comando... (6 segundos)\n")

    listening_lock.set()  # sinaliza: estou usando o mic
    try:
        rec = KaldiRecognizer(model, SAMPLE_RATE)
        start = time.time()
        full_text = ""

        with sd.RawInputStream(samplerate=SAMPLE_RATE, channels=1,
                               dtype="int16", blocksize=BLOCK_SIZE) as stream:
            while time.time() - start < 6:
                data, _ = stream.read(BLOCK_SIZE)
                if rec.AcceptWaveform(bytes(data)):
                    result = json.loads(rec.Result())
                    full_text += " " + result.get("text", "")

        # captura qualquer texto parcial que sobrou
        partial = json.loads(rec.FinalResult()).get("text", "")
        if partial:
            full_text += " " + partial

        full_text = full_text.strip()

        if full_text:
            send_prompt_to_claude(full_text)
        else:
            print("⚠️ Nada entendido.")
    finally:
        listening_lock.clear()  # libera o mic para os outros listeners
        print("🔓 Mic liberado — retomando escuta.\n")

def clap_listener(profile):
    rms_thresh = profile["rms_threshold"]
    sim_thresh = profile["similarity_threshold"]
    last_clap  = 0.0
    clap_count = 0
    first_time = 0.0

    print(f"  👏 Palmas: ativo (rms≥{rms_thresh:.4f}, sim≥{sim_thresh:.2f})")

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                        dtype="float32", blocksize=BLOCK_SIZE) as stream:
        while True:
            # FIX: se o lock estiver ativo, descarta o chunk e aguarda
            if listening_lock.is_set():
                stream.read(BLOCK_SIZE)  # drena o buffer sem processar
                continue

            chunk, _ = stream.read(BLOCK_SIZE)
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            now = time.time()

            if rms < rms_thresh:
                if clap_count == 1 and (now - first_time) > DOUBLE_CLAP_WINDOW:
                    clap_count = 0
                continue

            if (now - last_clap) < CLAP_COOLDOWN:
                continue

            feat  = extract_features(chunk)
            score = score_similarity(feat, profile)

            if score >= sim_thresh:
                last_clap  = now
                clap_count += 1
                print(f"\r  👏 Palma {clap_count} (score={score:.2f}, rms={rms:.4f})   ")

                if clap_count == 1:
                    first_time = now
                elif clap_count >= 2:
                    if (now - first_time) <= DOUBLE_CLAP_WINDOW:
                        clap_count = 0
                        # FIX: roda em thread separada para não bloquear o loop
                        threading.Thread(
                            target=_activate_sequence,
                            daemon=True
                        ).start()
                    else:
                        clap_count = 1
                        first_time = now

def _activate_sequence():
    """Sequência de ativação rodando fora do loop de leitura de áudio."""
    open_apps()
    time.sleep(3)
    listen_and_send_prompt()

def voice_listener():
    if not MODEL_PATH or not os.path.exists(MODEL_PATH):
        print(f"  🔇 Voz: modelo não encontrado em:\n     {MODEL_PATH}")
        return

    print(f'  🎙️  Voz: aguardando "{WAKE_WORDS[0]}"')
    rec = KaldiRecognizer(model, SAMPLE_RATE)

    with sd.RawInputStream(samplerate=SAMPLE_RATE, channels=1,
                           dtype="int16", blocksize=BLOCK_SIZE) as stream:
        while True:
            # FIX: pausa quando listen_and_send está usando o mic
            if listening_lock.is_set():
                stream.read(BLOCK_SIZE)  # drena o buffer
                continue

            data, _ = stream.read(BLOCK_SIZE)

            if rec.AcceptWaveform(bytes(data)):
                text = json.loads(rec.Result()).get("text", "").lower()
            else:
                text = json.loads(rec.PartialResult()).get("partial", "").lower()

            if text:
                print(f"\r  🎙️  Ouvindo: {text:<45}", end="")

            for wake in WAKE_WORDS:
                if wake in text:
                    print("\n🔥 Wake word detectada!")
                    rec.Reset()
                    threading.Thread(
                        target=_activate_sequence,
                        daemon=True
                    ).start()
                    break

def main():
    print("\n" + "═" * 50)
    print("  🤖  J A R V I S  — Assistente de Ativação")
    print("═" * 50)

    profile = load_profile()

    print("\n" + "═" * 50)
    print("  JARVIS ATIVO — Ctrl+C para encerrar")
    print("═" * 50 + "\n")

    if profile:
        # FIX: não passa mais `model` como argumento (é global)
        threading.Thread(target=clap_listener, args=(profile,), daemon=True).start()
    else:
        print("  👏 Palmas: desativado (sem perfil calibrado)")

    threading.Thread(target=voice_listener, daemon=True).start()

    print()
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n\n🔇 JARVIS encerrado. Até logo!\n")


if __name__ == "__main__":
    main()