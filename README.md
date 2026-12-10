# 🅿 Smart Parking | XLA HNUE

**Phiên bản 1.0 — Hệ thống giám sát và quản lý chỗ đỗ xe thông minh từ ảnh camera cố định.**

Dự án cuối kỳ môn Xử lí ảnh số. Sử dụng OpenCV và HOG + SVM để phân loại trạng thái ô đỗ. Không cần GPU, không nhận dạng biển số, không theo dõi danh tính người hoặc xe.

![Ảnh kết quả thực nghiệm đã lưu](tai_lieu/hinh/actual.jpg)

## Tải phần mềm đầy đủ (kèm 1.000 ảnh PKLot)

**[Mở bản phát hành SMART PARKING V1.0 – v1.0.0](https://github.com/stu745102114-jpg/Smart-Parking-XLA-HNUE/releases/tag/v1.0.0)**

Tại mục **Assets (tệp đính kèm)**, chọn `SMART_PARKING_V1.0_FULL.zip.zip` (khoảng 319 MB). Đây là gói đầy đủ nhóm đã đăng, gồm mã nguồn, dữ liệu, mô hình và tài liệu. Tệp `Source code (zip)` do GitHub tạo tự động chỉ chứa nội dung kho mã nguồn, **không chứa bộ 1.000 ảnh gốc**.

Sau khi giải nén gói đầy đủ: chạy `CAI_DAT.bat` → `KIEM_TRA_DATASET_1000.bat` → `KHOI_CHAY_1000.bat`. Không cần huấn luyện lại. Xem mục hướng dẫn bên dưới.

## Kết quả nổi bật

| Chỉ số | OpenCV | HOG + SVM |
|---|---:|---:|
| Accuracy (độ chính xác) | 89,32% | **99,16%** |
| Precision (độ chuẩn xác) | 74,72% | 98,97% |
| Recall (độ bao phủ ô có xe) | 89,86% | 97,82% |
| Macro F1 (F1 trung bình hai lớp) | 87,03% | 98,91% |
| Đếm đúng số chỗ trống | 15,22% | 85,87% |
| Đúng trạng thái toàn bãi | 12,50% | 85,87% |
| MAE (sai số tuyệt đối trung bình số ô trống) | 2,707 | 0,190 |

Đây là **kết quả Test (kiểm thử) đã lưu** của 200 ảnh UFPR04, không phải kết quả mô phỏng: 5.531/5.578 ô đúng, 47 ô sai; 158/184 ảnh đủ nhãn đúng toàn bãi. Có 22 lượt ô thiếu nhãn trạng thái. Train (huấn luyện) 600 ảnh, Validation (hiệu chỉnh) 200 ảnh, Test 200 ảnh, tách theo ngày. 28 ROI (vùng quan tâm) mỗi ảnh, tối đa 28.000 lượt ROI toàn bộ bộ dữ liệu. Không suy rộng kết quả sang camera khác.

![Biểu đồ so sánh](tai_lieu/hinh/compare.png)

## Quy trình và chức năng

![Quy trình](tai_lieu/hinh/flow.png)

- Cắt ROI, biến đổi phối cảnh về 128 × 128; chuyển ảnh xám, so sánh CLAHE và Gaussian.
- OpenCV: mật độ biên Canny sau phép đóng ảnh + độ lệch chuẩn cường độ.
- HOG (biểu đồ phân bố hướng gradient): 8.100 đặc trưng; StandardScaler (chuẩn hóa đặc trưng) + LinearSVC (SVM tuyến tính). Cấu hình chọn trên Validation: Gaussian 3 × 3, C = 0.01.
- Giao diện Streamlit: giới thiệu, phân tích một ảnh, kiểm thử hàng loạt, minh họa thuật toán, kết quả thực nghiệm đã lưu, hướng dẫn.
- Ma trận nhầm lẫn, phân tích lỗi theo thời tiết và vị trí, tải ảnh/CSV/ZIP. Màu xanh: trống; đỏ: có xe; vàng: chưa xác định. Không tự động tìm ô ngoài sơ đồ.

## Chạy nhanh (Windows 10/11)

1. Cài Python 3.11 64-bit từ [python.org](https://www.python.org/downloads/), có Python Launcher (`py`).
2. Giải nén vào một thư mục riêng; chạy `CAI_DAT.bat` (cần mạng để cài thư viện).
3. Chạy `KIEM_TRA_NHANH.bat`, sau đó `KHOI_CHAY_1000.bat`.
4. Mở **http://127.0.0.1:8503** và giữ cửa sổ CMD mở.
5. Nếu chưa có PKLot thật, chọn **Mô phỏng – kiểm tra chức năng** để chạy trực tiếp, hoặc **Kết quả thực nghiệm đã lưu** để xem số liệu thật. Hai chế độ không được đánh đồng.

Có thể chạy từ CMD tại thư mục gốc:

```cmd
.venv\Scripts\python.exe -m streamlit run khoi_chay_1000.py --server.address 127.0.0.1 --server.port 8503
```

## Chạy đúng bộ 1.000 ảnh của nhóm

Kho mã nguồn này **không có 1.000 ảnh gốc và nhan.json**. Ưu tiên tải gói đầy đủ từ bản phát hành ở đầu trang. Nếu dùng bản mã nguồn nhẹ, cần cung cấp nguyên thư mục `du_lieu/pklot_1000` từ lần huấn luyện chính thức (có `anh/` và `nhan.json`). Chạy `TAO_ZIP_DAY_DU.bat` để ghép bộ dữ liệu đó vào bản phân phối đầy đủ; nhập đường dẫn tới thư mục pklot_1000 gốc. Hoặc sao chép nguyên thư mục đó vào đúng vị trí.

Chạy `KIEM_TRA_DATASET_1000.bat` để kiểm tra số ảnh, chia tập, ROI và SHA-256 (mã băm) của manifest (tệp danh mục) và mô hình. Không sửa mã băm để bỏ qua kiểm tra. Công cụ không xác minh hash từng ảnh do không có hash ảnh gốc.

Sau đó chọn PKLot – 1.000 ảnh → Kiểm thử hàng loạt → Test → Toàn bộ (200 ảnh) → cả hai thuật toán. Không cần huấn luyện lại. Có thể thử tải từ nguồn bằng `TAI_DU_LIEU_1000.bat`, nhưng nếu manifest khác bản đã khóa, dùng dữ liệu gốc của nhóm thay vì ghi đè mô hình.

## Tài liệu và cấu trúc

```text
ma_nguon/       Đọc ảnh, ROI, tiền xử lý, HOG, SVM, chỉ số
mo_hinh/        Mô hình đã khóa và cấu hình
du_lieu/       Dữ liệu mô phỏng; PKLot thật ghép riêng
ket_qua/        Kết quả Test đã lưu và một ảnh đối chiếu mẫu
google_colab/  Notebook (sổ tay) bảo vệ và thực nghiệm
tai_lieu/      Báo cáo, hình minh họa, kịch bản
khoi_chay_1000.py      Giao diện chính
trang_bao_cao.py      Trang giới thiệu và minh họa
giao_dien_hang_loat.py Giao diện kiểm thử
xu_ly_hang_loat.py    Xử lý hàng loạt
```

- [Báo cáo Word](tai_lieu/BAO_CAO_CUOI_KY_XLA_BAI_DO_XE.docx)
- [Notebook bảo vệ](google_colab/BAO_CAO_BAO_VE_XLA_PKLOT_1000.ipynb)
- [Hướng dẫn chạy nhóm](HUONG_DAN_CHAY_NHOM.docx) (bản hướng dẫn trước khi thêm các trang V1.0; cách cài và ghép dữ liệu vẫn áp dụng)
- [Kịch bản báo cáo](tai_lieu/KICH_BAN_BAO_VE.md)
- [Hướng dẫn đăng GitHub](HUONG_DAN_GITHUB.md)
- [Kết quả CSV](ket_qua/pklot_test_20261204_001631_248119/tong_hop.csv)

## Phân biệt hai gói

- Kho mã nguồn: mã Python, mô hình, dữ liệu mô phỏng, kết quả Test đã lưu, một ảnh đối chiếu mẫu, notebook bảo vệ và báo cáo. Một số ảnh đối chiếu và tài liệu phiên bản cũ được lược khỏi kho để tải nhanh hơn.
- Release v1.0.0: bản đầy đủ do nhóm đóng gói với bộ 1.000 ảnh. Dùng bản này để tái kiểm thử chính thức.

## Nguồn và giới hạn sử dụng

PKLot: Almeida, P. R. L. và cộng sự (2015), *PKLot – A robust dataset for parking lot classification*, Expert Systems with Applications, 42(11), 4937–4949. [Trang nguồn](https://web.inf.ufpr.br/vri/databases/parking-lot-database/) · [Bản phân phối Voxel51](https://huggingface.co/datasets/Voxel51/PKLot). Ảnh minh họa PKLot đã được chú thích nguồn; kiểm tra điều kiện giấy phép và quyền chia sẻ trước khi công khai dữ liệu, ảnh dẫn xuất và báo cáo. Các thư viện có giấy phép riêng. Nhóm tự quyết định giấy phép mã nguồn của mình; chưa gán giấy phép mở cho toàn bộ gói.

Chỉ sử dụng các file joblib (mô hình) đáng tin cậy của nhóm. Không mở dữ liệu hoặc mô hình từ nguồn lạ. Không công khai thông tin sinh viên, tài khoản, khóa truy cập hoặc dữ liệu cá nhân. Phạm vi: camera cố định, 28 ô đã có ROI; che khuất, ánh sáng và camera khác vẫn có thể làm sai dự đoán.
