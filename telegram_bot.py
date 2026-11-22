import os
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
from rag_chain import get_bds_bot_with_memory, extract_phone_number

load_dotenv()

bds_bot = get_bds_bot_with_memory()
ADMIN_CHAT_ID = os.getenv("ADMIN_TELEGRAM_ID")

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Chào anh/chị! Em là trợ lý tư vấn dự án BĐS. "
        "Anh/chị đang quan tâm căn hộ mấy phòng ngủ hoặc tầm tài chính bao nhiêu ạ?"
    )

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = update.message.text
    chat_id = str(update.effective_chat.id)
    user_name = update.effective_user.full_name or "Khách hàng"

    # 1. Kiểm tra và báo về máy Admin nếu khách để lại SĐT
    phone = extract_phone_number(user_text)
    if phone and ADMIN_CHAT_ID:
        alert_text = (
            f"🔥 KHÁCH HÀNG MỚI ĐỂ LẠI SĐT!\n"
            f"- Kênh: Telegram\n"
            f"- Tên khách: {user_name} (ID: {chat_id})\n"
            f"- SĐT: {phone}\n"
            f"- Tin nhắn gốc: {user_text}"
        )
        await context.bot.send_message(chat_id=ADMIN_CHAT_ID, text=alert_text)

    # 2. Gọi AI trả lời kèm theo session_id riêng biệt cho Telegram
    response = bds_bot.invoke(
        {"input": user_text},
        config={"configurable": {"session_id": f"tg_{chat_id}"}}
    )
    await update.message.reply_text(response["answer"])

if __name__ == "__main__":
    app = ApplicationBuilder().token(os.getenv("TELEGRAM_TOKEN")).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    print("Bot Telegram đang chạy 24/7...")
    app.run_polling()
