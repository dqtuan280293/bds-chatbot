""" 
Xử lý cho nhiều dự án, 
mỗi dự án 1 folder, 
có file tổng hợp txt
 """

import os
import glob
import shutil
import hashlib
import io
import pymupdf
from PIL import Image, ImageStat
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

load_dotenv()

DATA_DIR = "./tai_lieu_du_an"
SUMMARY_DIR = "./tong_quan_du_an"
DB_DIR = "./chroma_db"
IMG_DIR = "./hinh_anh"


def is_useful_image(image_bytes: bytes) -> bool:
    if len(image_bytes) < 35 * 1024:
        return False
    try:
        img = Image.open(io.BytesIO(image_bytes))
        width, height = img.size
        if width < 400 or height < 300:
            return False
        rgb_img = img.convert("RGB")
        stat = ImageStat.Stat(rgb_img)
        if (sum(stat.stddev) / 3) < 25:
            return False
        return True
    except Exception:
        return False


def generate_unified_project_overview(project_name: str, combined_project_text: str) -> str:
    print(f"AI dang tong hop toan bo tai lieu cua du an [{project_name}]...")
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
    trimmed_text = combined_project_text[:80000]
    prompt = (
        f"Bạn là Giám đốc Dự án Bất Động Sản. Dưới đây là toàn bộ nội dung được trích xuất từ NHIỀU file tài liệu khác nhau "
        f"(Brochure, Bảng giá, Chính sách...) của dự án '{project_name}'.\n"
        "Hãy tổng hợp và đối chiếu tất cả các tài liệu này thành DUY NHẤT MỘT BẢN HỒ SƠ TỔNG QUAN DỰ ÁN hoàn chỉnh, mạch lạc và thống nhất số liệu.\n\n"
        "CẤU TRÚC BẮT BUỘC:\n"
        "1. Tên dự án chính thức & Khu vực (Ghi rõ Phường/Xã, Quận/Huyện, Tỉnh/Thành phố)\n"
        "2. Chủ đầu tư & Đơn vị phát triển/vận hành\n"
        "3. Quy mô dự án (Diện tích, số tòa/phân khu, tổng số căn, mật độ)\n"
        "4. Các loại hình sản phẩm, diện tích chi tiết và BẢNG GIÁ BÁN CẬP NHẬT NHẤT\n"
        "5. Chính sách bán hàng, tiến độ thanh toán & ưu đãi vay ngân hàng\n"
        "6. Tiện ích nội khu & kết nối ngoại khu nổi bật\n"
        "7. Pháp lý & Thời gian bàn giao dự kiến\n"
        "8. Điểm mạnh độc tôn (USP) để tư vấn chốt khách\n\n"
        "LƯU Ý: Nếu các file có thông tin bổ sung cho nhau, hãy ghép nối mạch lạc. Tuyệt đối không tự bịa số liệu.\n\n"
        f"TOÀN BỘ DỮ LIỆU CỦA DỰ ÁN {project_name}:\n{trimmed_text}"
    )
    return llm.invoke(prompt).content


def generate_master_catalog(all_overviews: dict) -> str:
    print("Dang lap Muc luc Danh sach Toan bo Du an...")
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
    combined_summaries = ""
    for proj_name, overview in all_overviews.items():
        combined_summaries += f"\n=== DỰ ÁN: {proj_name} ===\n{overview[:3000]}\n"

    prompt = (
        "Dựa trên thông tin các dự án dưới đây, hãy lập một BẢNG DANH SÁCH TỔNG HỢP TẤT CẢ DỰ ÁN ĐANG PHÂN PHỐI.\n"
        "Với mỗi dự án, hãy tóm tắt ngắn gọn trong 3-4 gạch đầu dòng: Tên dự án, Khu vực (Quận/Huyện/Thành phố), Loại hình sản phẩm, Khoảng giá bán, Điểm nổi bật nhất.\n"
        "Mục đích để nhân viên tư vấn tra cứu nhanh xem công ty đang có những dự án nào ở khu vực nào.\n\n"
        f"{combined_summaries}"
    )
    return llm.invoke(prompt).content


def ingest_multi_projects():
    for folder in [DB_DIR, IMG_DIR, SUMMARY_DIR]:
        if os.path.exists(folder):
            shutil.rmtree(folder)
        os.makedirs(folder)

    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Da tao thu muc {DATA_DIR}. Hay tao thu muc con theo ten tung du an va bo file PDF vao!")
        return

    projects_map = {}

    for item in os.listdir(DATA_DIR):
        item_path = os.path.join(DATA_DIR, item)
        if os.path.isdir(item_path):
            pdfs = glob.glob(os.path.join(item_path, "**/*.pdf"), recursive=True)
            if pdfs:
                projects_map[item] = pdfs

    root_pdfs = glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    if root_pdfs:
        projects_map["Du_An_Tong_Hop"] = root_pdfs

    if not projects_map:
        print("Khong tim thay file PDF nao trong tai_lieu_du_an!")
        return

    all_documents = []
    all_project_overviews = {}

    for project_folder_name, pdf_files in projects_map.items():
        clean_proj_name = project_folder_name.replace("_", " ")
        print(f"\n==========================================")
        print(f"DANG XU LY DU AN: {clean_proj_name} ({len(pdf_files)} file PDF)")
        print(f"==========================================")

        project_all_texts = []

        for file_path in pdf_files:
            file_name = os.path.basename(file_path)
            raw_prefix = os.path.splitext(file_name)[0].replace(" ", "_")
            file_prefix = f"{project_folder_name}_{raw_prefix}"
            doc = pymupdf.open(file_path)
            print(f"  Doc file: {file_name} ({len(doc)} trang)...")

            hash_counts = {}
            for page_num in range(len(doc)):
                for img in doc[page_num].get_images(full=True):
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    img_hash = hashlib.md5(base_image["image"]).hexdigest()
                    hash_counts[img_hash] = hash_counts.get(img_hash, 0) + 1

            for page_num in range(len(doc)):
                page = doc[page_num]
                page_text = page.get_text("text").strip()
                if page_text:
                    project_all_texts.append(f"[File: {file_name} - Trang {page_num+1}]\n{page_text}")

                image_list = page.get_images(full=True)
                saved_imgs = []
                for img_index, img in enumerate(image_list):
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    img_bytes = base_image["image"]
                    img_hash = hashlib.md5(img_bytes).hexdigest()

                    if hash_counts.get(img_hash, 0) > 1 or not is_useful_image(img_bytes):
                        continue

                    ext = base_image["ext"]
                    img_filename = f"{file_prefix}_p{page_num+1}_img{img_index+1}.{ext}"
                    img_filepath = os.path.join(IMG_DIR, img_filename)

                    with open(img_filepath, "wb") as f:
                        f.write(img_bytes)
                    saved_imgs.append(img_filename)

                full_content = f"[Dự án: {clean_proj_name} | Nguồn: {file_name} - Trang {page_num+1}]\n{page_text}"
                if saved_imgs:
                    img_tags = "\n".join([f"[GUI_ANH: {img}]" for img in saved_imgs])
                    full_content += f"\n\nHình ảnh minh họa đi kèm trang này:\n{img_tags}"

                if page_text or saved_imgs:
                    all_documents.append(
                        Document(
                            page_content=full_content,
                            metadata={"project": clean_proj_name, "source": file_name, "type": "detail"}
                        )
                    )

        combined_project_text = "\n\n".join(project_all_texts)
        if combined_project_text.strip():
            overview_text = generate_unified_project_overview(clean_proj_name, combined_project_text)
            all_project_overviews[clean_proj_name] = overview_text

            summary_filepath = os.path.join(SUMMARY_DIR, f"Tong_quan_{project_folder_name}.txt")
            with open(summary_filepath, "w", encoding="utf-8") as f:
                f.write(overview_text)
            print(f"  Da tao 1 file tong quan duy nhat cho du an: {summary_filepath}")

            all_documents.append(
                Document(
                    page_content=f"[HỒ SƠ TỔNG QUAN CHÍNH THỨC CỦA DỰ ÁN: {clean_proj_name}]\n{overview_text}",
                    metadata={"project": clean_proj_name, "type": "overview"}
                )
            )

    if all_project_overviews:
        master_catalog = generate_master_catalog(all_project_overviews)
        catalog_path = os.path.join(SUMMARY_DIR, "00_Danh_sach_tat_ca_du_an.txt")
        with open(catalog_path, "w", encoding="utf-8") as f:
            f.write(master_catalog)
        print(f"\nDa tao Muc luc chung toan bo du an tai: {catalog_path}")

        all_documents.append(
            Document(
                page_content=f"[DANH SÁCH TOÀN BỘ CÁC DỰ ÁN VÀ KHU VỰC ĐANG PHÂN PHỐI]\n{master_catalog}",
                metadata={"type": "master_catalog"}
            )
        )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=250,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "]
    )
    chunks = text_splitter.split_documents(all_documents)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=DB_DIR)
    print(f"\nHOAN TAT! Da xu ly {len(projects_map)} du an thanh {len(chunks)} doan du lieu chuan xac.")


if __name__ == "__main__":
    ingest_multi_projects()
