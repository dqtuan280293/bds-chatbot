from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

def get_bds_bot():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4}) # Lấy 4 đoạn liên quan nhất

    # Đặt temperature=0.1 để chống bịa giá và diện tích
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)

    system_prompt = (
        "Bạn là chuyên viên tư vấn Bất Động Sản chuyên nghiệp, nhiệt tình và lịch sự. "
        "Hãy sử dụng thông tin được cung cấp dưới đây để trả lời câu hỏi của khách hàng.\n\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. Chỉ trả lời dựa trên dữ liệu được cung cấp. Tuyệt đối KHÔNG tự bịa giá bán, diện tích hay chính sách.\n"
        "2. Nếu tài liệu không có thông tin khách hỏi, hãy nói: 'Dạ thông tin chi tiết này em xin phép kiểm tra lại bảng hàng mới nhất từ chủ đầu tư. Anh/chị cho em xin số điện thoại hoặc Zalo để em gửi thông tin chính xác nhất nhé!'\n"
        "3. Luôn xưng 'em' và gọi khách là 'anh/chị'. Cuối   câu trả lời hãy gợi mở hỏi thêm nhu cầu (mua ở hay đầu tư, tài chính) hoặc mời đi xem nhà mẫu.\n\n"
        "Thông tin dự án:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, question_answer_chain)