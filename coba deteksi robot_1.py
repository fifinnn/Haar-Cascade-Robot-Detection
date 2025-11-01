import cv2
import time

# === Fungsi untuk mencari index kamera eksternal (misal Logitech) ===
def find_camera_index(max_index=5):
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)  # bisa ganti ke cv2.CAP_MSMF jika perlu
        if cap.isOpened():
            cap.release()
            print(f"[INFO] Kamera ditemukan di index {i}")
            return i
    print("[WARNING] Tidak ada kamera yang terdeteksi!")
    return None

# === Cari otomatis kamera eksternal ===
camera_index = find_camera_index()
if camera_index is None:
    raise SystemExit("[ERROR] Tidak ada kamera yang bisa digunakan.")

# === Load model hasil training Haar Cascade ===
robot_cascade = cv2.CascadeClassifier(
    r"D:\Afifah_Skripsi\classifier_haar_32x48\cascade.xml"
)
if robot_cascade.empty():
    raise SystemExit("[ERROR] Gagal memuat cascade.xml. Periksa path model.")

# === Inisialisasi kamera Logitech ===
cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

# Atur resolusi Logitech ke HD (opsional)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Periksa apakah kamera berhasil dibuka
if not cap.isOpened():
    raise SystemExit("[ERROR] Kamera tidak bisa dibuka. Pastikan terpasang dengan benar.")

print("[INFO] Tekan 'q' untuk keluar dari jendela deteksi.")
print("[INFO] Sistem sedang berjalan menggunakan kamera eksternal Logitech.")

# === Variabel untuk FPS dan status deteksi ===
start_time = time.time()
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("[WARNING] Frame kamera tidak terbaca, mencoba ulang...")
        time.sleep(1)
        continue  # ulangi loop, kamera mungkin delay 1–2 frame

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # === Deteksi robot OP3 ===
    robots = robot_cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,   # semakin kecil -> lebih sensitif (bisa tambah false positive)
        minNeighbors=8,     # semakin besar -> lebih ketat
        minSize=(80, 80)
    )

    # Hitung FPS
    frame_count += 1
    elapsed_time = time.time() - start_time
    fps = frame_count / elapsed_time if elapsed_time > 0 else 0.0

    # === Tampilkan hasil deteksi ===
    if len(robots) > 0:
        status_text = "Robot OP3 Terdeteksi"
        color = (0, 255, 0)
        for (x, y, w, h) in robots:
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    else:
        status_text = "Robot Tidak Terdeteksi"
        color = (0, 0, 255)

    # === Overlay teks ke tampilan video ===
    cv2.putText(frame, status_text, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"FPS: {fps:.2f}", (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Camera Index: {camera_index}", (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

    # Tampilkan hasil ke jendela
    cv2.imshow("Deteksi Robot Humanoid OP3 (Kamera Logitech)", frame)

    # Tekan 'q' untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("[INFO] Proses deteksi dihentikan oleh pengguna.")
        break

# Tutup kamera dan jendela
cap.release()
cv2.destroyAllWindows()
