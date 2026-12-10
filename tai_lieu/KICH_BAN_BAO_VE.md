# Kịch bản bảo vệ – Smart Parking V1.0

Gợi ý 15 phút, điều chỉnh theo thời lượng thầy yêu cầu. Không phân công đóng góp thực tế thay cho nhóm; mỗi bạn xác nhận phần mình thực hiện và hiểu rõ code.

| Thời lượng | Nội dung | Màn hình |
|---|---|---|
| 3 phút | Bài toán, ROI cố định, dữ liệu 600/200/200, hạn chế | Giới thiệu dự án |
| 5 phút | Biến đổi phối cảnh, ảnh xám, Gaussian, Canny, Closing, HOG 8.100 chiều, SVM, C=0.01 | Minh họa thuật toán / Colab |
| 7 phút | Chọn ảnh theo yêu cầu thầy, chạy nhận diện, thử 10 hoặc 200 ảnh Test, đối chiếu nhãn và xuất file | Phân tích một ảnh / Kiểm thử hàng loạt |

**Kết luận**: Test 200 ảnh, 5.531/5.578 lượt ô có nhãn đúng (99,16%); 158/184 ảnh đủ nhãn đúng toàn bãi (85,87%); 47 ô sai, 22 ô thiếu nhãn. Macro F1 98,91%; MAE 0,190 ô. OpenCV đối chứng 89,32%. Không gọi 100% trên Train là kết quả kiểm thử.

**Câu hỏi cần chuẩn bị:** Tại sao dùng ROI? Tại sao HOG có 8.100 phần tử? Gaussian giảm nhiễu như thế nào? SVM học từ đâu? Tại sao chia theo ngày? Vì sao Accuracy từng ô khác đúng toàn bãi? Xe ngoài ROI và bị che hoàn toàn xử lý thế nào? Vì sao không dùng Test chọn tham số? Các câu trả lời chi tiết ở notebook bảo vệ.

**Dự phòng:** Chuẩn bị bản ZIP đầy đủ đã kiểm tra, kết nối internet chỉ cần để cài thư viện hoặc mở Colab. Nếu không thể chạy trực tiếp dữ liệu thật, trình bày trang kết quả đã lưu và nói rõ đó là lần chạy trước; mô phỏng chỉ dùng minh họa chức năng. Không dùng kết quả giả hoặc thay nhãn để làm đẹp báo cáo.
