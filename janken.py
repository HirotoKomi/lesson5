import math
import os
import random
import threading
import time
import urllib.request
import wave
import cv2
import mediapipe as mp
import pyaudio
from mediapipe.tasks.python import BaseOptions, vision

# 音声フォルダは、このスクリプトと同じ場所の "audio" を使う
AUDIO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio")

HANDS_LIST = ["グー", "チョキ", "パー"]
WIN_CONDITIONS = [("グー", "チョキ"), ("チョキ", "パー"), ("パー", "グー")]

TIME_LIMIT = 3.0    # 手を認識する制限時間（秒）
STABLE_FRAMES = 5   # 同じ手がこのフレーム数続いたら確定する
WINDOW_NAME = "Janken (q: quit)"

# 手の認識モデル（初回起動時に自動でダウンロードする）
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")


def create_detector():
    if not os.path.exists(MODEL_PATH):
        print("手の認識モデルをダウンロードしています...")
        # 途中で失敗しても壊れたファイルが残らないように、一時ファイルに保存する
        temp_path = MODEL_PATH + ".tmp"
        urllib.request.urlretrieve(MODEL_URL, temp_path)
        os.replace(temp_path, MODEL_PATH)

    # 日本語を含むフォルダでも読めるように、中身を渡す
    with open(MODEL_PATH, "rb") as f:
        model = f.read()

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=model),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7)
    return vision.HandLandmarker.create_from_options(options)


def play_wav(filename):
    filepath = os.path.join(AUDIO_DIR, filename)
    if not os.path.exists(filepath):
        print(f"音声ファイルが見つかりません: {filepath}")
        return

    with wave.open(filepath, "rb") as wf:
        p = pyaudio.PyAudio()
        try:
            stream = p.open(format=p.get_format_from_width(wf.getsampwidth()),
                            channels=wf.getnchannels(),
                            rate=wf.getframerate(),
                            output=True)
            data = wf.readframes(1024)
            while data:
                stream.write(data)
                data = wf.readframes(1024)
            stream.stop_stream()
            stream.close()
        finally:
            p.terminate()


def detect_gesture(landmarks):
    """
    指先が第2関節より手首から遠ければ「伸びている」とみなして
    グー・チョキ・パーを判定する（親指は使わない）
    """
    wrist = landmarks[0]

    def distance(i):
        return math.hypot(landmarks[i].x - wrist.x, landmarks[i].y - wrist.y)

    def is_extended(tip, pip):
        return distance(tip) > distance(pip)

    index = is_extended(8, 6)     # 人差し指
    middle = is_extended(12, 10)  # 中指
    ring = is_extended(16, 14)    # 薬指
    pinky = is_extended(20, 18)   # 小指

    count = sum([index, middle, ring, pinky])

    if count == 0:
        return "グー"
    if count == 2 and index and middle:
        return "チョキ"
    if count == 4:
        return "パー"
    return "判定不能"


def read_user_hand(cap, detector):
    """
    カメラから手を読み取る。
    戻り値: (手 or None, 終了が要求されたか)
    """
    # 音声再生中にたまった古い映像を捨てる
    for _ in range(5):
        cap.grab()

    last = None
    streak = 0
    start_time = time.time()

    while time.time() - start_time < TIME_LIMIT:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)  # 鏡のように表示する
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        results = detector.detect_for_video(image, int(time.monotonic() * 1000))

        detected = None
        if results.hand_landmarks:
            landmarks = results.hand_landmarks[0]
            height, width = frame.shape[:2]
            for point in landmarks:
                center = (int(point.x * width), int(point.y * height))
                cv2.circle(frame, center, 4, (0, 255, 0), -1)
            detected = detect_gesture(landmarks)

        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            return None, True

        if detected in HANDS_LIST:
            streak = streak + 1 if detected == last else 1
            last = detected
            if streak >= STABLE_FRAMES:
                return detected, False
        else:
            last = None
            streak = 0

    return None, False


def show_win_effect(cap, duration=3.0):
    """勝利の演出：紙吹雪と点滅する文字を表示しながら、勝利の音を鳴らす"""
    # 音を鳴らしている間も映像が止まらないように、別のスレッドで再生する
    sound = threading.Thread(target=play_wav, args=("win.wav",))
    sound.start()

    confetti = []
    start_time = time.time()

    while time.time() - start_time < duration:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]

        # 紙吹雪を上から追加する [x, y, 横の速さ, 落ちる速さ, 色]
        for _ in range(8):
            color = tuple(random.randint(50, 255) for _ in range(3))
            confetti.append([random.randrange(width), 0,
                             random.randint(-3, 3), random.randint(8, 18), color])

        for piece in confetti:
            piece[0] += piece[2]
            piece[1] += piece[3]
            x, y = piece[0], piece[1]
            cv2.rectangle(frame, (x, y), (x + 8, y + 14), piece[4], -1)
        confetti = [c for c in confetti if c[1] < height]

        # 文字を画面の中央に置き、色を交互に切り替える
        text = "YOU WIN!"
        font = cv2.FONT_HERSHEY_TRIPLEX
        scale = width / 250
        (text_width, text_height), _ = cv2.getTextSize(text, font, scale, 4)
        position = ((width - text_width) // 2, (height + text_height) // 2)
        color = (0, 255, 255) if int(time.time() * 6) % 2 == 0 else (0, 80, 255)
        cv2.putText(frame, text, position, font, scale, (0, 0, 0), 12, cv2.LINE_AA)
        cv2.putText(frame, text, position, font, scale, color, 4, cv2.LINE_AA)

        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    sound.join()


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("カメラを開けませんでした。接続とアクセス許可を確認してください。")
        return

    print("=" * 40)
    print("★ 簡易じゃんけんアプリへようこそ ★")
    print("（カメラ画面で q を押すと終了します）")
    print("=" * 40)

    is_aiko = False

    try:
        with create_detector() as detector:
            while True:
                if is_aiko:
                    print("\n「あいこでしょ！」")
                    play_wav("aiko.wav")
                else:
                    print("\n「じゃんけん、ぽん！」")
                    play_wav("start.wav")

                user_hand, quit_requested = read_user_hand(cap, detector)
                if quit_requested:
                    break
                if not user_hand:
                    print("手の認識に失敗しました。もう一度カメラに手をかざしてください。")
                    play_wav("again.wav")
                    time.sleep(1)
                    continue

                pc_hand = random.choice(HANDS_LIST)
                print(f"\nあなた: 【 {user_hand} 】  VS  PC: 【 {pc_hand} 】")

                if user_hand == pc_hand:
                    print("→ あいこです！もう一度！")
                    is_aiko = True
                    time.sleep(1)
                    continue

                if (user_hand, pc_hand) in WIN_CONDITIONS:
                    print("\nあなたの勝ちです！おめでとうございます！")
                    show_win_effect(cap)
                else:
                    print("\nあなたの負けです！残念！")
                    play_wav("lose.wav")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("=" * 40)
        print("ゲームを終了します。")


if __name__ == "__main__":
    main()