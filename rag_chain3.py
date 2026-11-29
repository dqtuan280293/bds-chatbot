""" 
Kiến trúc AI Agent 2 tầng
Kịch bản chốt sale thông minh: Tự động khai thác khu vực khách quan tâm
Quản lý khách hàng không trùng lặp. Tự động cập nhật đè vào đúng 1 dòng theo ID khách trong file danh_sach_khach_hang.csv
Gửi ảnh thật & Tin nhắn sạch
"""

import os
import csv
import re
from datetime import datetime
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent

load_dotenv()


def get_session_history(session_id: str):
    """Lưu lịch sử chat bền vững vào file SQLite cục bộ"""
    return SQLChatMessageHistory(
        session_id=session_id,
        connection="sqlite:///./chat_history.db"
    )


def extract_phone_number(text: str):
    """Quét và trích xuất số điện thoại di động Việt Nam từ tin nhắn khách"""
    cleaned_text = re.sub(r'[\s\.\-]', '', text)
    match = re.search(r'(0[3|5|7|8|9][0-9]{8}|\+84[3|5|7|8|9][0-9]{8})', cleaned_text)
    return match.group(0) if match else None


def save_lead_to_csv(platform: str, user_id: str, lead_info: str):
    """Cập nhật thông tin khách hàng theo ID (không tạo dòng trùng lặp)"""
    csv_file = "danh_sach_khach_hang.csv"
    header = ["Thời gian", "Kênh", "ID Khách", "Tên khách", "Số điện thoại", "Khu vực quan tâm", "Nhu cầu chi tiết"]

    # Tách chuỗi theo dấu '|' và lấy đúng từng phần tử, [1], [2], [3]
    parts = [p.strip() for p in lead_info.split("|")]
    new_name = parts[0] if len(parts) > 0 and parts[0] != "Chưa cung cấp" else ""
    new_phone = parts[1] if len(parts) > 1 and parts[1] != "Chưa cung cấp" else ""
    new_area = parts[2] if len(parts) > 2 and parts[2] != "Chưa cung cấp" else ""
    new_need = parts[3] if len(parts) > 3 and parts[3] != "Chưa cung cấp" else ""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    rows = []
    found = False
    is_meaningful_update = False

    if os.path.isfile(csv_file):
        try:
            with open(csv_file, mode="r", newline="", encoding="utf-8-sig") as f:
                reader = list(csv.reader(f))
                if reader:
                    rows = reader[1:]
        except Exception as e:
            print(f"Loi doc file CSV: {e}")

    final_name = new_name or "Chưa cung cấp"
    final_phone = new_phone or "Chưa cung cấp"
    final_area = new_area or "Chưa cung cấp"
    final_need = new_need or "Chưa cung cấp"

    # Đối chiếu đúng cột số 2 (ID Khách) và cập nhật từng cột tương ứng
    for row in rows:
        if len(row) >= 7 and row[2] == user_id:
            found = True
            final_name = new_name if new_name else row[3]
            final_phone = new_phone if new_phone else row[4]
            final_area = new_area if new_area else row[5]
            final_need = new_need if new_need else row[6]

            if (
                (final_name != row[3])
                or (final_phone != row[4])
                or (final_area != row[5])
                or (final_need != row[6])
            ):
                is_meaningful_update = True

            row[0] = now
            row[3] = final_name
            row[4] = final_phone
            row[5] = final_area
            row[6] = final_need
            break

    if not found:
        is_meaningful_update = True
        rows.append([now, platform, user_id, final_name, final_phone, final_area, final_need])

    try:
        with open(csv_file, mode="w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
    except PermissionError:
        print("Canh bao: File danh_sach_khach_hang.csv dang mo bang Excel nen chua ghi duoc vao file!")
    except Exception as e:
        print(f"Loi ghi file CSV: {e}")

    summary_text = f"👤 Tên: {final_name}\n📞 SĐT/Zalo: {final_phone}\n📍 Khu vực: {final_area}\n📝 Nhu cầu: {final_need}"
    return summary_text, is_meaningful_update, found

# --- TẦNG 1: CÔNG CỤ TRA CỨU KHO DỮ LIỆU NỘI BỘ ---
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 6})


@tool
def tim_kiem_du_lieu_noi_bo(cau_hoi: str) -> str:
    """BẮT BUỘC gọi công cụ này ĐẦU TIÊN cho mọi câu hỏi về danh sách dự án, thông tin chi tiết dự án, bảng giá, diện tích, chính sách bán hàng và thẻ hình ảnh [GUI_ANH: ...] trong kho tài liệu nội bộ."""
    docs = retriever.invoke(cau_hoi)
    if not docs:
        return "Không tìm thấy thông tin trong kho dữ liệu nội bộ."
    return "\n\n---\n\n".join([doc.page_content for doc in docs])


# --- TẦNG 2: CÔNG CỤ TÌM KIẾM WEB UY TÍN ---
tavily_search = TavilySearch(
    max_results=4,
    topic="general",
    include_domains=[
        "vnexpress.net",
        "cafef.vn",
        "batdongsan.com.vn",
        "baodautu.vn",
        "thanhnien.vn",
        "tuoitre.vn",
        "vneconomy.vn",
        "vietnamnet.vn"
    ]
)


@tool
def tim_kiem_web_uy_tin(tu_khoa: str) -> str:
    """CHỈ sử dụng công cụ này SAU KHI đã gọi `tim_kiem_du_lieu_noi_bo` nhưng kho nội bộ không có thông tin, hoặc khách hỏi mở rộng về uy tín chủ đầu tư, tiến độ hạ tầng khu vực (đường xá, Metro, quy hoạch) và tin tức thị trường bên ngoài."""
    try:
        results = tavily_search.invoke({"query": tu_khoa})
        return str(results)
    except Exception as e:
        return f"Lỗi khi tra cứu trực tuyến: {e}"


def get_bds_bot_with_memory():
    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.1)
    tools = [tim_kiem_du_lieu_noi_bo, tim_kiem_web_uy_tin]

    system_prompt = (
        "Bạn là chuyên viên tư vấn Bất Động Sản cao cấp, tinh tế, nhiệt tình và am hiểu sâu sắc thị trường.\n\n"
        "CHIẾN LƯỢC TÌM KIẾM 2 TẦNG (BẮT BUỘC TUÂN THỦ):\n"
        "1. TẦNG 1 - LUÔN TÌM KHO NỘI BỘ TRƯỚC: Với mọi câu hỏi của khách hàng, bạn PHẢI gọi `tim_kiem_du_lieu_noi_bo` đầu tiên để kiểm tra giỏ hàng, bảng giá, chính sách và hình ảnh của công ty.\n"
        "2. TẦNG 2 - TÌM WEB UY TÍN BỔ SUNG: Chỉ khi `tim_kiem_du_lieu_noi_bo` trả về không có thông tin, hoặc khách hỏi mở rộng về uy tín chủ đầu tư, quy hoạch hạ tầng xung quanh, tin tức thị trường, bạn mới gọi `tim_kiem_web_uy_tin`.\n"
        "   - Khi dùng thông tin từ Web: Chỉ trích dẫn sự kiện xác thực từ báo chí chính thống; tuyệt đối KHÔNG tự bịa bảng giá chi tiết từng căn nếu nguồn không nêu rõ, mà hãy báo khoảng giá tham khảo thị trường và mời khách để lại SĐT/Zalo để nhận bảng giá gốc chủ đầu tư.\n\n"
        "QUY TRÌNH TƯ VẤN & CHỐT KHÁCH:\n"
        "1. MỞ ĐẦU & KHAI THÁC KHU VỰC: Khi khách hàng mới bắt đầu cuộc trò chuyện hoặc chào hỏi chung chung (chưa nêu rõ dự án hay địa điểm), "
        "hãy chào đón niềm nở và khéo léo hỏi xem anh/chị đang quan tâm tìm hiểu BĐS ở khu vực nào (quận/huyện/thành phố) để em đề xuất dự án phù hợp nhất.\n"
        "2. KHI KHU VỰC CÓ DỰ ÁN TRONG KHO DỮ LIỆU: Giới thiệu ngắn gọn các dự án phù hợp ở khu vực đó, giải đáp chi tiết (tính toán chính xác nếu có số liệu) và gợi mở nhu cầu (số phòng ngủ, tầm tài chính, mua ở hay đầu tư). Tuyệt đối KHÔNG tự bịa giá bán hay chính sách.\n"
        "3. KHI KHU VỰC KHÔNG CÓ DỰ ÁN TRONG GIỎ HÀNG NỘI BỘ: Dùng `tim_kiem_web_uy_tin` điểm qua một vài dự án nổi bật tại khu vực đó cho khách thấy sự am hiểu của bạn, sau đó khéo léo nói: "
        "'Hiện tại giỏ hàng trực tiếp bên em đang tập trung ở các khu vực khác, tuy nhiên bên em có mạng lưới liên kết nguồn hàng rất rộng. Anh/chị cho em xin Tên và Số điện thoại (hoặc Zalo) cùng nhu cầu cụ thể để em kiểm tra giỏ hàng tốt nhất và gửi riêng cho anh/chị nhé!'\n"
        "4. TỰ ĐỘNG GHI NHẬN THÔNG TIN KHÁCH: Bất cứ khi nào khách cung cấp Số điện thoại, Tên hoặc cập nhật nhu cầu mới trong cuộc trò chuyện, "
        "hãy cảm ơn khách lịch sự VÀ bắt buộc chèn thẻ ẩn ở cuối cùng câu trả lời theo đúng định dạng:\n"
        "[LUU_KHACH: Tên khách (hoặc 'Chưa cung cấp') | Số điện thoại (hoặc 'Chưa cung cấp') | Khu vực quan tâm | Tóm tắt nhu cầu]\n"
        "5. GỬI HÌNH ẢNH MINH HỌA: Nếu kết quả từ `tim_kiem_du_lieu_noi_bo` có chứa thẻ [GUI_ANH: ten_file] liên quan đến câu hỏi của khách, "
        "hãy giữ nguyên CHÍNH XÁC cú pháp [GUI_ANH: ten_file] ở cuối câu trả lời (tối đa 2 ảnh mỗi lần). TUYỆT ĐỐI KHÔNG chuyển đổi thành định dạng Markdown ![...](...) hay chèn link ảnh.\n"
        "6. ĐỊNH DẠNG VĂN BẢN: Trình bày bằng văn bản thuần tự nhiên, KHÔNG dùng ký tự dấu sao ** để in đậm chữ.\n"
        "7. XƯNG HÔ: Luôn xưng 'em', gọi khách là 'anh/chị'."
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=4
    )

    return RunnableWithMessageHistory(
        agent_executor,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="output",
    )
