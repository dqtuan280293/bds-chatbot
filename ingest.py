""" import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

def ingest_docs():
    # 1. Đọc file PDF dự án BĐS
    loader = PyPDFLoader("du_an_bds.pdf")
    documents = loader.load()

    # 2. Cắt nhỏ văn bản thành các đoạn 1000 ký tự để AI dễ tìm kiếm
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)

    # 3. Lưu vào Vector DB cục bộ
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory="./chroma_db")
    print("Đã nạp xong dữ liệu dự án vào bộ nhớ!")

if __name__ == "__main__":
    ingest_docs()
 """

import os
import glob
import shutil
import fitz  # PyMuPDF
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

DATA_DIR = "./tai_lieu_du_an"
DB_DIR = "./chroma_db"
IMG_DIR = "./hinh_anh"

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
        doc = fitz.open(file_path)
        print(f"Đang đọc văn bản và tách ảnh từ: {file_name} ({len(doc)} trang)...")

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
                xref, *_ = img
                base_image = doc.extract_image(xref)
                width = base_image["width"]
                height = base_image["height"]

                # Bỏ qua icon, logo nhỏ (chỉ giữ ảnh mặt bằng, phối cảnh > 300x300 px)
                if width < 300 or height < 300:
                    continue

                ext = base_image["ext"]
                img_filename = f"{file_prefix}_p{page_num+1}_img{img_index+1}.{ext}"
                img_filepath = os.path.join(IMG_DIR, img_filename)

                with open(img_filepath, "wb") as f:
                    f.write(base_image["image"])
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
    print(f"Hoàn tất! Đã tạo {len(chunks)} đoạn dữ liệu và trích xuất ảnh vào thư mục {IMG_DIR}.")

if __name__ == "__main__":
    ingest_pdf_text_and_images()
