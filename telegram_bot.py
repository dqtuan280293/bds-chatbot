import os
import re
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
from rag_chain import get_bds_bot_with_memory, extract_phone_number

load_dotenv()

bds_bot = get_bds_bot_with_memory()
ADMIN_CHAT_ID = os.getenv("ADMIN_TELEGRAM_ID")

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Chào anh/chị! Em là trợ lý tư vấn dự án Bất Động Sản. "
        "Anh/chị đang quan tâm dự án nào, căn hộ mấy phòng ngủ hay muốn xem bảng giá, mặt bằng ạ?"
    )

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = update.message.text
    chat_id = str(update.effective_chat.id)
    user_name = update.effective_user.full_name or "Khách hàng"

    # 1. Tự động quét SĐT khách để lại và báo ngay về Telegram cá nhân của bạn
    phone = extract_phone_number(user_text)
    if phone and ADMIN_CHAT_ID:
        alert_text = (
            f"🔥 KHÁCH HÀNG MỚI ĐỂ LẠI SĐT!\n"
            f"- Kênh: Telegram\n"
            f"- Khách hàng: {user_name} (ID: {chat_id})\n"
            f"- SĐT: {phone}\n"
            f"- Tin nhắn gốc: {user_text}"
        )
        await context.bot.send_message(chat_id=ADMIN_CHAT_ID, text=alert_text)

    # 2. Gọi AI xử lý câu hỏi kèm lịch sử hội thoại
    response = await bds_bot.ainvoke(
        {"input": user_text},
        config={"configurable": {"session_id": f"tg_{chat_id}"}}
    )
    raw_answer = response["answer"]

    # 3. Tách tên file ảnh từ thẻ [GUI_ANH: ...] và xóa thẻ khỏi tin nhắn chữ
    image_files = re.findall(r'\[GUI_ANH:\s*([^\]]+)\]', raw_answer)
    clean_text = re.sub(r'\[GUI_ANH:\s*[^\]]+\]', '', raw_answer).strip()

    # Gửi tin nhắn văn bản sạch sẽ cho khách trước
    if clean_text:
        await update.message.reply_text(clean_text)

    # Gửi từng hình ảnh thật từ thư mục hinh_anh/ (tối đa 2 ảnh tránh spam)
    for img_name in image_files[:2]:
        img_path = os.path.join("hinh_anh", img_name.strip())
        if os.path.exists(img_path):
            with open(img_path, "rb") as photo:
                await update.message.reply_photo(photo=photo)

if __name__ == "__main__":
    app = ApplicationBuilder().token(os.getenv("TELEGRAM_TOKEN")).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    print("Bot Telegram đang chạy 24/7...")
    app.run_polling()
