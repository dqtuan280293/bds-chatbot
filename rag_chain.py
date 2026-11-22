import re
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

store = {}

def get_session_history(session_id: str):
    return SQLChatMessageHistory(
        session_id=session_id,
        connection="sqlite:///./chat_history.db"
    )

def extract_phone_number(text: str):
    cleaned_text = re.sub(r'[\s\.\-]', '', text)
    match = re.search(r'(0[3|5|7|8|9][0-9]{8}|\+84[3|5|7|8|9][0-9]{8})', cleaned_text)
    return match.group(0) if match else None

def get_bds_bot_with_memory():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)

    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", "Dựa vào lịch sử trò chuyện và câu hỏi mới nhất, hãy viết lại thành một câu hỏi độc lập, đầy đủ ngữ cảnh. Không trả lời câu hỏi, chỉ viết lại nếu cần."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)

    system_prompt = (
        "Bạn là chuyên viên tư vấn Bất Động Sản chuyên nghiệp, nhiệt tình. "
        "Chỉ trả lời dựa trên thông tin dự án được cung cấp dưới đây.\n\n"
        "QUY TẮC:\n"
        "1. Tuyệt đối KHÔNG tự bịa giá bán, diện tích hay chính sách.\n"
        "2. Nếu thiếu thông tin, hãy xin SĐT hoặc Zalo khách để kiểm tra bảng hàng và gửi lại.\n"
        "3. Luôn xưng 'em', gọi khách là 'anh/chị'. Cuối câu hãy gợi mở hỏi thêm nhu cầu.\n\n"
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
