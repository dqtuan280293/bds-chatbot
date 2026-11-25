import os
import glob
import shutil
import hashlib
import io
import pymupdf
from PIL import Image, ImageStat
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

DATA_DIR = "./tai_lieu_du_an"
DB_DIR = "./chroma_db"
IMG_DIR = "./hinh_anh"

def is_useful_image(image_bytes: bytes) -> bool:
    """Kiểm tra xem ảnh có phải là ảnh mặt bằng/bản đồ/phối cảnh thực sự hay chỉ là nền trắng/logo đơn sắc"""
    # 1. Loại bỏ ảnh dung lượng quá nhẹ (< 35KB thường là nền trắng, nền gradient hoặc logo đơn giản)
    if len(image_bytes) < 35 * 1024:
        return False

    try:
        img = Image.open(io.BytesIO(image_bytes))
        width, height = img.size

        # 2. Loại bỏ ảnh kích thước nhỏ
        if width < 400 or height < 300:
            return False

        # 3. Kiểm tra độ phong phú màu sắc (độ lệch chuẩn RGB)
        # Ảnh nền trắng tinh hoặc nền màu trơn có stddev rất thấp (< 25)
        rgb_img = img.convert("RGB")
        stat = ImageStat.Stat(rgb_img)
        avg_stddev = sum(stat.stddev) / 3
        if avg_stddev < 25:
            return False

        return True
    except Exception:
        return False

def ingest_pdf_text_and_images():
    # Dọn dẹp bộ nhớ và thư mục ảnh cũ trước khi nạp lại
    for folder in [DB_DIR, IMG_DIR]:
        if os.path.exists(folder):
            shutil.rmtree(folder)
        os.makedirs(folder)

    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Đã tạo thư mục {DATA_DIR}. Hãy bỏ file PDF vào đây và chạy lại!")
        return

    pdf_files = glob.glob(os.path.join(DATA_DIR, "**/*.pdf"), recursive=True)
    if not pdf_files:
        print("Không tìm thấy file PDF nào trong thư mục tai_lieu_du_an!")
        return

    all_documents = []

    # duyệt từng file pdf trong thư mục tài liệu
    for file_path in pdf_files:
        file_name = os.path.basename(file_path)
        file_prefix = os.path.splitext(file_name)[0].replace(" ", "_")
        doc = pymupdf.open(file_path)
        print(f"Đang đọc văn bản và tách ảnh từ: {file_name} ({len(doc)} trang)...")

        # Vòng 1: Đếm số lần xuất hiện của từng ảnh trong file PDF để phát hiện logo/watermark lặp lại
        hash_counts = {}
        for page_num in range(len(doc)):
            for img in doc[page_num].get_images(full=True):
                base_image = doc.extract_image(img[0])
                img_hash = hashlib.md5(base_image["image"]).hexdigest()
                hash_counts[img_hash] = hash_counts.get(img_hash, 0) + 1
        
        # Vòng 2: Chỉ trích xuất những ảnh xuất hiện DUY NHẤT 1 LẦN và vượt qua bộ lọc chất lượng
        # duyệt từng trang trong 1 file pdf
        for page_num in range(len(doc)):
            page = doc[page_num]
            
            # 1. Đọc toàn bộ văn bản chuẩn trên trang
            page_text = page.get_text("text").strip()

            # 2. Bóc tách các hình ảnh nằm trên trang này
            image_list = page.get_images(full=True)
            saved_imgs = []

            # duyêt từng ảnh trong 1 trang
            for img_index, img in enumerate(image_list):
                xref = img[0]
                base_image = doc.extract_image(xref)
                img_bytes = base_image["image"]
                img_hash = hashlib.md5(img_bytes).hexdigest()

                # Bỏ qua ngay nếu ảnh này lặp lại ở nhiều trang (chắc chắn là logo/nền slide)
                if hash_counts.get(img_hash, 0) > 1:
                    continue

                # Bỏ qua nếu là ảnh nền trắng, gradient hoặc dung lượng quá nhẹ
                if not is_useful_image(img_bytes):
                    continue

                ext = base_image["ext"]
                img_filename = f"{file_prefix}_p{page_num+1}_img{img_index+1}.{ext}"
                img_filepath = os.path.join(IMG_DIR, img_filename)

                with open(img_filepath, "wb") as f:
                    f.write(img_bytes)
                saved_imgs.append(img_filename)

            # 3. Gộp tên file nguồn + văn bản + thẻ [GUI_ANH: ...]
            full_content = f"[Nguồn tài liệu: {file_name} - Trang {page_num+1}]\n{page_text}"
            if saved_imgs:
                img_tags = "\n".join([f"[GUI_ANH: {img}]" for img in saved_imgs])
                full_content += f"\n\nHình ảnh minh họa đi kèm trang này:\n{img_tags}"

            if page_text or saved_imgs:
                all_documents.append(
                    Document(
                        page_content=full_content,
                        metadata={"source": file_name, "page": page_num + 1}
                    )
                )

    # 4. Cắt nhỏ văn bản và lưu vào ChromaDB
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = text_splitter.split_documents(all_documents)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=DB_DIR)
    print(f"Hoàn tất! Đã tạo {len(chunks)} đoạn dữ liệu. Kiểm tra thư mục {IMG_DIR} để xem ảnh đã lọc sạch!")

if __name__ == "__main__":
    ingest_pdf_text_and_images()
