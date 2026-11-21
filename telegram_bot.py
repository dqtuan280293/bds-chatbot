import os
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
from rag_chain import get_bds_bot

load_dotenv()
rag_chain = get_bds_bot()

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Chào anh/chị! Em là trợ lý tư vấn dự án BĐS. Anh/chị đang quan tâm căn hộ mấy phòng ngủ hoặc tầm tài chính bao nhiêu ạ?")

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = update.message.text
    # Gọi bộ não RAG xử lý câu hỏi
    response = rag_chain.invoke({"input": user_text})
    await update.message.reply_text(response["answer"])

if __name__ == "__main__":
    app = ApplicationBuilder().token(os.getenv("TELEGRAM_TOKEN")).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    print("Bot Telegram đang chạy...")
    app.run_polling()
