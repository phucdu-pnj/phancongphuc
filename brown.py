from pathlib import Path  # Thư viện chuẩn có sẵn trong Python.
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import animation

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None
# ---------- 1. CÁC THÔNG SỐ CÓ THỂ THAY ĐỔI ----------
N_PARTICLES = 3          # Từ 1 đến 6 hạt để bảng tọa độ dễ đọc.
BOX_MIN, BOX_MAX = -5.0, 5.0
D = 0.55                # Hệ số khuếch tán: đơn vị độ dài^2 / giây.
FPS = 30                # Số khung hình mỗi giây của video.
VIDEO_SECONDS = 40     # Thời lượng video.
DT = 1.0 / FPS          # Bước thời gian mô phỏng, tính bằng giây.
SEED = 2026             # Đổi số này để có bộ quỹ đạo khác.
TRAIL_POINTS = None     # None: giữ toàn bộ đường đi; 180: giữ 180 điểm.
DPI = 100               # Với figsize=(16, 9): video 1600 x 900 pixel.
SHOW_WINDOW = False     # True: xem thêm hoạt ảnh sau khi xuất video.

# Để trống nếu lệnh ffmpeg đã chạy được trong Terminal.
# Trên Windows có thể điền: FFMPEG_PATH = r"C:\ffmpeg\bin\ffmpeg.exe"
FFMPEG_PATH = ""

OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
COLORS = ["#2563eb", "#dc2626", "#15803d", "#9333ea", "#d97706", "#0891b2"]


# ---------- 2. PHẢN XẠ TẠI THÀNH HỘP ----------
def reflect(position, low, high):
    """Gấp tọa độ về [low, high], kể cả khi vượt nhiều lần chiều dài hộp."""
    width = high - low
    folded = (position - low) % (2.0 * width)
    return low + width - np.abs(folded - width)


# ---------- 3. TÍNH TOÀN BỘ QUỸ ĐẠO BẰNG NUMPY ----------
def simulate(n_frames, n_particles, dt, diffusion, low, high, seed):
    """Trả về mảng (khung hình, hạt, tọa độ XYZ)."""
    if n_frames < 2 or n_particles < 1:
        raise ValueError("Cần ít nhất 2 khung hình và 1 hạt.")
    if not (high > low and dt > 0 and diffusion >= 0):
        raise ValueError("Cần BOX_MAX > BOX_MIN, DT > 0 và D >= 0.")

    rng = np.random.default_rng(seed)
    positions = np.empty((n_frames, n_particles, 3), dtype=float)
    center, width = (low + high) / 2.0, high - low
    positions[0] = rng.uniform(center - 0.1 * width,
                               center + 0.1 * width,
                               size=(n_particles, 3))

    # Mỗi trục có bước Gaussian độc lập, phương sai 2 * D * dt.
    sigma = np.sqrt(2.0 * diffusion * dt)
    steps = rng.normal(0.0, sigma, size=(n_frames - 1, n_particles, 3))
    for k in range(1, n_frames):
        candidate = positions[k - 1] + steps[k - 1]
        positions[k] = reflect(candidate, low, high)

    if not np.all(np.isfinite(positions)):
        raise ValueError("Tọa độ không hữu hạn; hãy kiểm tra các thông số.")
    if np.any(positions < low) or np.any(positions > high):
        raise RuntimeError("Có hạt vượt ra ngoài hộp.")
    return positions


# ---------- 4. BỐ CỤC XYZ, XY, YZ, XZ ----------
def build_animation(positions):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    n_frames, n_particles, _ = positions.shape
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.text(0.055, 0.953, "CHUYỂN ĐỘNG BROWN TRONG HỘP KÍN",
             fontsize=22, weight="bold", color="#172b4d")
    fig.text(0.055, 0.913,
             f"{n_particles} hạt độc lập  |  Biên phản xạ  |  "
             f"D = {D:g}  |  {BOX_MIN:g} ≤ X, Y, Z ≤ {BOX_MAX:g}",
             fontsize=12, color="#526477")
    clock = fig.text(0.055, 0.868, "", fontsize=12, color="#172b4d")

    ax3d = fig.add_axes([0.015, 0.195, 0.68, 0.66], projection="3d")
    ticks = np.linspace(BOX_MIN, BOX_MAX, 5)
    ax3d.set(xlim=(BOX_MIN, BOX_MAX), ylim=(BOX_MIN, BOX_MAX),
             zlim=(BOX_MIN, BOX_MAX), xlabel="X", ylabel="Y", zlabel="Z",
             xticks=ticks, yticks=ticks, zticks=ticks)
    ax3d.set_box_aspect((1, 1, 1))
    ax3d.view_init(elev=23, azim=-58)
    ax3d.tick_params(labelsize=9)
    ax3d.tick_params(axis="x", pad=0)
    ax3d.tick_params(axis="y", pad=8)
    for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        axis.pane.set_facecolor((0.91, 0.94, 0.97, 0.35))

    # Vẽ đủ 12 cạnh để thể hiện một hộp kín.
    for direction in range(3):
        fixed = [j for j in range(3) if j != direction]
        for a in (BOX_MIN, BOX_MAX):
            for b in (BOX_MIN, BOX_MAX):
                edge = np.empty((2, 3))
                edge[:, direction] = [BOX_MIN, BOX_MAX]
                edge[:, fixed[0]], edge[:, fixed[1]] = a, b
                ax3d.plot(*edge.T, color="#94a3b8", lw=0.9, alpha=0.65)

    projections = [(0, 1, "XY"), (1, 2, "YZ"), (0, 2, "XZ")]
    axes2d = []
    for row, (a, b, name) in enumerate(projections):
        ax = fig.add_axes([0.735, 0.705 - row * 0.30, 0.235, 0.215])
        ax.set(xlim=(BOX_MIN, BOX_MAX), ylim=(BOX_MIN, BOX_MAX),
               xticks=ticks, yticks=ticks, xlabel="XYZ"[a], ylabel="XYZ"[b])
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"MẶT PHẲNG {name}", fontsize=12, weight="bold", pad=8)
        ax.set_facecolor("#f8fafc")
        ax.grid(True, ls=":", alpha=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)
        axes2d.append(ax)

    fig.text(0.055, 0.172, "TỌA ĐỘ HIỆN TẠI (X, Y, Z)",
             fontsize=11, weight="bold", color="#526477")
    fig.text(0.055, 0.018,
             "Hạt được coi là điểm • Độ dài dùng đơn vị quy ước • "
             "Đường màu: quỹ đạo đã đi • Chấm lớn: vị trí hiện tại",
             fontsize=9, color="#64748b")

    paths3d, dots3d, paths2d, dots2d, labels = [], [], [], [], []
    for i in range(n_particles):
        color = COLORS[i]
        paths3d.append(ax3d.plot([], [], [], color=color, lw=1.5, alpha=0.60)[0])
        dots3d.append(ax3d.plot([], [], [], linestyle="", marker="o",
                               color=color, ms=9, mec="white", mew=0.9)[0])
        paths2d.append([ax.plot([], [], color=color, lw=1.1, alpha=0.60)[0]
                        for ax in axes2d])
        dots2d.append([ax.plot([], [], linestyle="", marker="o", color=color,
                               ms=7, mec="white", mew=0.7)[0] for ax in axes2d])
        row, col = divmod(i, 3)
        labels.append(fig.text(0.055 + col * 0.222, 0.134 - row * 0.055, "",
                               color=color, fontsize=11, va="top",
                               fontfamily="DejaVu Sans Mono"))

    # Chỉ đọc dữ liệu đã tính; không sinh ngẫu nhiên trong hàm update.
    # Vì vậy video, hình chiếu và CSV luôn dùng đúng cùng một quỹ đạo.
    def update(frame):
        start = 0 if TRAIL_POINTS is None else max(0, frame - TRAIL_POINTS + 1)
        for i in range(n_particles):
            trail = positions[start:frame + 1, i]
            x, y, z = positions[frame, i]
            paths3d[i].set_data_3d(trail[:, 0], trail[:, 1], trail[:, 2])
            dots3d[i].set_data_3d([x], [y], [z])
            for j, (a, b, _) in enumerate(projections):
                paths2d[i][j].set_data(trail[:, a], trail[:, b])
                dots2d[i][j].set_data([positions[frame, i, a]],
                                     [positions[frame, i, b]])
            labels[i].set_text(f"Hạt {i + 1}\n({x:+.2f}, {y:+.2f}, {z:+.2f})")
        clock.set_text(f"t = {frame * DT:6.2f} s   |   "
                       f"Khung hình {frame + 1}/{n_frames}")

    ani = animation.FuncAnimation(
        fig, update, frames=n_frames, init_func=lambda: update(0),
        interval=1000 / FPS, blit=False, repeat=False, cache_frame_data=False,
    )
    return fig, ani, update


# ---------- 5. LƯU TỌA ĐỘ VÀ XUẤT VIDEO ----------
def main():
    if not 1 <= N_PARTICLES <= len(COLORS):
        raise ValueError("N_PARTICLES phải nằm trong khoảng từ 1 đến 6.")
    if FPS <= 0 or VIDEO_SECONDS <= 0 or DPI <= 0:
        raise ValueError("FPS, VIDEO_SECONDS và DPI phải lớn hơn 0.")
    if TRAIL_POINTS is not None and (not isinstance(TRAIL_POINTS, int)
                                     or TRAIL_POINTS < 1):
        raise ValueError("TRAIL_POINTS phải là None hoặc số nguyên dương.")
    ffmpeg_path = FFMPEG_PATH
    if ffmpeg_path:
        if not Path(ffmpeg_path).is_file():
            raise RuntimeError(f"Không tìm thấy FFmpeg tại đường dẫn: {ffmpeg_path}")
    elif imageio_ffmpeg is not None:
        ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    if ffmpeg_path:
        matplotlib.rcParams["animation.ffmpeg_path"] = ffmpeg_path
    if not animation.writers.is_available("ffmpeg"):
        raise RuntimeError(
            "Chưa tìm thấy FFmpeg. Cài từ https://ffmpeg.org/download.html "
            "rồi thêm thư mục bin vào PATH, hoặc điền FFMPEG_PATH trong mã."
        )

    n_frames = int(round(FPS * VIDEO_SECONDS))
    positions = simulate(n_frames, N_PARTICLES, DT, D, BOX_MIN, BOX_MAX, SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "toa_do_brown.csv"
    rows = np.column_stack((
        np.repeat(np.arange(n_frames) * DT, N_PARTICLES),
        np.tile(np.arange(1, N_PARTICLES + 1), n_frames),
        positions.reshape(-1, 3),
    ))
    np.savetxt(csv_path, rows, delimiter=",", comments="",
               header="time_s,particle_id,x,y,z",
               fmt=["%.6f", "%d", "%.6f", "%.6f", "%.6f"])

    fig, ani, update = build_animation(positions)
    writer = animation.FFMpegWriter(
        fps=FPS, codec="libx264",
        extra_args=["-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        metadata={"title": "Brownian motion in a closed box"},
    )
    video_path = OUTPUT_DIR / "brown_3d.mp4"

    def progress(frame, total):
        if frame % max(1, int(FPS * 5)) == 0 or frame == total - 1:
            print(f"Đang xuất video: {frame + 1}/{total} khung hình", flush=True)

    try:
        ani.save(str(video_path), writer=writer, dpi=DPI, progress_callback=progress)
        update(n_frames - 1)
        fig.savefig(OUTPUT_DIR / "quy_dao_cuoi.png", dpi=DPI, facecolor="white")
        print(f"Đã lưu video: {video_path}")
        print(f"Đã lưu tọa độ: {csv_path}")
        if SHOW_WINDOW:
            update(0)
            plt.show()
    finally:
        plt.close(fig)


if __name__ == "__main__":
    main()