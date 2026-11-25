import os
import shutil

# Chỉ xóa thư mục ảnh trích xuất và bộ nhớ AI (GIỮ LẠI thư mục tai_lieu_du_an)
FOLDERS_TO_RESET = [
    "./hinh_anh",        # Thư mục chứa ảnh đã trích xuất
    "./chroma_db"        # Cơ sở dữ liệu vector của AI
]

def reset_cache_and_images():
    print("⚠️  Hành động này sẽ xóa thư mục 'hinh_anh' và 'chroma_db' (Các file PDF gốc được GIỮ NGUYÊN).")
    confirm = input("Bạn có chắc chắn muốn làm mới không? (gõ 'yes' để xác nhận): ")

    if confirm.strip().lower() != "yes":
        print("❌ Đã hủy thao tác.")
        return

    for folder in FOLDERS_TO_RESET:
        if os.path.exists(folder):
            try:
                shutil.rmtree(folder)
                print(f"🗑️  Đã xóa dữ liệu cũ: {folder}")
            except Exception as e:
                print(f"⚠️  Lỗi khi xóa {folder} (hãy bấm Ctrl+C tắt bot trước khi chạy lệnh này): {e}")
                return
        
        os.makedirs(folder, exist_ok=True)
        print(f"📁 Đã tạo lại thư mục trống: {folder}")

    print("\n✅ Hoàn tất làm mới! Toàn bộ file PDF trong 'tai_lieu_du_an/' vẫn nguyên vẹn.")
    print("👉 Bước tiếp theo: Chạy 'python ingest.py' để trích xuất lại ảnh sạch và nạp lại dữ liệu.")

if __name__ == "__main__":
    reset_cache_and_images()
