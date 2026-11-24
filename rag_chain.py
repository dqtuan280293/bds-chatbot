import re
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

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

def get_bds_bot_with_memory():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    # Tìm 6 đoạn dữ liệu liên quan nhất để đủ thông tin nếu có nhiều dự án
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
    
    # Temperature = 0.1 giúp AI trả lời chính xác tuyệt đối số liệu, không bịa đặt
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)

    # Bước 1: Viết lại câu hỏi ngắn của khách thành câu đầy đủ ngữ cảnh dựa trên lịch sử chat
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", "Dựa vào lịch sử trò chuyện và câu hỏi mới nhất, hãy viết lại thành một câu hỏi độc lập, đầy đủ ngữ cảnh. Không trả lời câu hỏi, chỉ viết lại nếu cần."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)

    # Bước 2: Quy tắc tư vấn, chống bịa giá và giữ nguyên thẻ [GUI_ANH: ...] từ PDF
    system_prompt = (
        "Bạn là chuyên viên tư vấn Bất Động Sản chuyên nghiệp, nhiệt tình và lịch sự. "
        "Chỉ trả lời dựa trên thông tin dự án được cung cấp dưới đây.\n\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. Tuyệt đối KHÔNG tự bịa giá bán, diện tích hay chính sách.\n"
        "2. Nếu tài liệu không có thông tin khách hỏi, hãy lịch sự nói: 'Dạ thông tin chi tiết này em xin phép kiểm tra lại bảng hàng mới nhất từ chủ đầu tư. Anh/chị cho em xin số điện thoại hoặc Zalo để em gửi thông tin chính xác nhất nhé!'\n"
        "3. Trong thông tin dự án bên dưới có đính kèm sẵn các thẻ hình ảnh dạng [GUI_ANH: ten_file]. "
        "Nếu khách hỏi xem mặt bằng, phối cảnh, vị trí hoặc thông tin liên quan đến đoạn văn bản có chứa thẻ [GUI_ANH: ...], "
        "hãy giữ nguyên thẻ [GUI_ANH: ten_file] đó ở cuối câu trả lời để hệ thống tự động gửi ảnh cho khách (tối đa 2 ảnh mỗi lần).\n"
        "4. Luôn xưng 'em', gọi khách là 'anh/chị'. Cuối câu trả lời hãy gợi mở hỏi thêm nhu cầu (mua ở hay đầu tư, tầm tài chính) hoặc mời đi xem nhà mẫu.\n\n"
        "Thông tin dự án:\n{context}"
    )

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    return RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )
