# Đánh giá Testset (Testset Review Notes)

Qua quá trình kiểm tra ngẫu nhiên 5 câu hỏi trong file `testset_v1.csv` do Ragas (gpt-4o-mini) tự động sinh, tôi rút ra một số nhận xét như sau:

## 1. Mức độ bám sát nội dung (Domain relevance)
- **Tốt:** 100% các câu hỏi đều sử dụng đúng thuật ngữ chuyên ngành (Bên kiểm soát dữ liệu, Dữ liệu cá nhân nhạy cảm, Dòng tiền từ hoạt động kinh doanh). Không có câu nào bị lạc đề hoặc hỏi các thông tin không có trong tài liệu.
- **Minh họa:** Câu số 2 *"Điều kiện nào để chuyển dữ liệu cá nhân của công dân Việt Nam ra nước ngoài?"* trích xuất trực tiếp từ Mục 1.4 của phần Nghị định 13/2023.

## 2. Chất lượng các câu hỏi phân tích/suy luận (Reasoning / Multi-context)
- **Tốt:** Ragas đã tổng hợp được các ngữ cảnh nằm rải rác để đặt câu hỏi. Ví dụ: câu *"Lợi nhuận sau thuế và dòng tiền từ hoạt động kinh doanh có phải là một không?"* là một câu rất hay vì đòi hỏi hệ thống RAG không chỉ tìm định nghĩa mà còn phải biết kết nối kiến thức để so sánh (Mục 2.3 và 2.5).
- **Hạn chế nhỏ:** Một vài câu hỏi dạng "multi-context" vẫn còn hơi trực tiếp và dễ đoán. Ví dụ câu *"Kể tên 11 quyền của chủ thể dữ liệu"* là dạng liệt kê thuần túy chứ chưa đòi hỏi tư duy sâu. Tôi đề xuất sửa lại thành một tình huống cụ thể: *"Nếu tôi không muốn nhận email quảng cáo nữa thì tôi có thể viện dẫn quyền nào trong Nghị định 13?"*.

## 3. Ground Truth (Đáp án chuẩn)
- Đáp án tham chiếu (`ground_truth`) do LLM tạo ra khá chính xác, ngôn từ mạch lạc. Nó không chỉ trích xuất (copy-paste) mà đã diễn đạt lại thành câu trả lời tự nhiên. Điều này rất có ích để đánh giá metric `Answer Relevancy` và `Faithfulness`.

## Kết luận
Bộ testset 40-50 câu hỏi này đạt chất lượng tốt, đủ độ khó và bao phủ đủ 2 domain pháp lý/tài chính để phục vụ làm bộ benchmark nội bộ cho hệ thống RAG.
