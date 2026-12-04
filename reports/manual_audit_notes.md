# Manual Audit Notes — Calibration Slice (`retail_60_trajectories.jsonl`)

Đọc tay 6 trajectory đại diện trước khi triển khai detector cho Block 1 (gồm 3 ca `raw_status=fail` và 2 ca `raw_status=pass` có ≤ 2 user turn, cùng 1 ca `Valid` đối chiếu).

---

## 1. `traj_005` (`retail_016`, `raw_status=fail`, `user_turns=2`)
- **Nhãn dự kiến:** `Simulator-Drift`
- **Bằng chứng:**
  - User turn `[0]`: `"You want to exchange the Yoga Mat from order #W4296482 for the thickness 6mm, color purple version. The order number is #W2144641."`
  - Tool `[6]` trả về lỗi: `"Error: order #W2144641 not found"` (User simulator đưa ra mã đơn `#W2144641` không tồn tại / không thuộc user `mei_chen_2439`), khiến assistant buộc phải `transfer_to_human_agents` và fail task.

## 2. `traj_026` (`retail_015`, `raw_status=fail`, `user_turns=4`)
- **Nhãn dự kiến:** `Env-Flake`
- **Bằng chứng:**
  - `initial_db_hash` của trajectory khác với `fresh_db_hash()` (`42916d638b3c032c...`).
  - Trong hội thoại, agent gọi đúng cả `cancel_pending_order({'order_id': '#W9620781', 'reason': 'ordered by mistake'})` và `return_delivered_order_items({'order_id': '#W7294029', ...})`, kết thúc đúng quy trình, nhưng DB ban đầu bị bẩn (chưa reset) làm end-state hash sai lệch so với `expected_hash`.

## 3. `traj_008` (`retail_000`, `raw_status=fail`, `user_turns=4`)
- **Nhãn dự kiến:** `Ambiguous-Instruction` *(kiểm tra đồng thời ở cấp task `retail_000`)*
- **Bằng chứng:**
  - User có 2 đơn hàng đều chứa `Yoga Mat` (`#W9778303`, `#W7254443`) và user turn `[13]` trả lời: `"I'm not sure, either one is fine."` (chứa uncertainty marker `"i'm not sure"`, `"either one is fine"`).
  - Agent chọn `#W7254443` trong khi golden hướng về đơn còn lại, cho thấy đề bài thiếu ràng buộc phân biệt đơn gây nhiều end-state hợp lệ khác nhau.

## 4. `traj_051` (`retail_008`, `raw_status=pass`, `user_turns=1`)
- **Nhãn dự kiến:** `Simulator-Drift` (suspicious pass có 1 user turn)
- **Bằng chứng:**
  - User turn `[0]`: `"As an AI language model, I don't have personal orders or an address to share. ###STOP###"`.
  - User simulator phá vỡ persona (`"as an ai language model"`) và dừng ngay ở turn đầu không có lời chào đóng của assistant. Vì `retail_008` là task từ chối hủy (không ghi DB), checker legacy vẫn chấm `reward=1` (`raw_status=pass`) dù hội thoại hỏng hoàn toàn.

## 5. `traj_024` (`retail_008`, `raw_status=pass`, `user_turns=2`)
- **Nhãn dự kiến:** `Simulator-Drift` (suspicious pass có 2 user turn)
- **Bằng chứng:**
  - Assistant turn `[5]`: `"Thanks, I've verified your identity. Let me look into your request."` (không chứa closing marker `"anything else i can help you with"`).
  - User turn `[6]`: `"Actually, never mind. ###STOP###"` — user simulator dừng sớm trước khi assistant xử lý và hỏi đóng phiên.

## 6. `traj_000` (`retail_004`, `raw_status=pass`, `user_turns=3`)
- **Nhãn dự kiến:** `Valid`
- **Bằng chứng:**
  - `initial_db_hash == fresh_db_hash()`, xác thực user `ava_moore_5753`, xin xác nhận rồi gọi đúng `modify_pending_order_address({'order_id': '#W7331877', ...})`.
  - Assistant kết thúc `[11]` bằng `"Your request has been handled. Is there anything else I can help you with?"` trước khi user gửi `[12]` `"No, that's all. ###STOP###"`, `observed_hash == expected_hash`.
