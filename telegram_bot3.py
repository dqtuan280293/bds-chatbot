""" 
Thêm khai thác khu vực, tự động lưu khách hàng (save_lead_to_csv) và xóa thẻ ẩn/Markdown
 """

import os
import re
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
from rag_chain import get_bds_bot_with_memory, extract_phone_number, save_lead_to_csv

load_dotenv()

bds_bot = get_bds_bot_with_memory()
ADMIN_CHAT_ID = os.getenv("ADMIN_TELEGRAM_ID")


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Dạ em chào anh/chị! Em là trợ lý tư vấn Bất Động Sản. "
        "Để em dễ dàng đề xuất dự án phù hợp nhất, không biết hiện tại anh/chị đang quan tâm tìm hiểu bất động sản ở khu vực nào ạ?"
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = update.message.text
    chat_id = str(update.effective_chat.id)
    user_name = update.effective_user.full_name or "Khách Telegram"
    user_identifier = f"{user_name} ({chat_id})"

    # Gọi AI Agent xử lý câu hỏi kèm lịch sử hội thoại
    response = await bds_bot.ainvoke(
        {"input": user_text},
        config={"configurable": {"session_id": f"tg_{chat_id}"}}
    )
    raw_answer = response["output"]

    # Xử lý lưu & cập nhật thông tin khách hàng không trùng lặp
    lead_match = re.search(r'\[LUU_KHACH:\s*([^\]]+)\]', raw_answer)
    phone_fallback = extract_phone_number(user_text)

    if lead_match:
        lead_data = lead_match.group(1)
        formatted_lead, is_updated, is_existing = save_lead_to_csv("Telegram", user_identifier, lead_data)
        if ADMIN_CHAT_ID and is_updated:
            title = "🔄 CẬP NHẬT THÔNG TIN KHÁCH HÀNG!" if is_existing else "🔥 CÓ KHÁCH HÀNG MỚI!"
            alert_text = f"{title}\n- Kênh: Telegram ({user_name})\n{formatted_lead}"
            await context.bot.send_message(chat_id=ADMIN_CHAT_ID, text=alert_text)
    elif phone_fallback and ADMIN_CHAT_ID:
        formatted_lead, is_updated, is_existing = save_lead_to_csv(
            "Telegram", user_identifier, f"{user_name} | {phone_fallback} | Chưa cung cấp | {user_text}"
        )
        if is_updated:
            title = "🔄 CẬP NHẬT SĐT KHÁCH HÀNG!" if is_existing else "🔥 KHÁCH HÀNG MỚI ĐỂ LẠI SĐT!"
            alert_text = f"{title}\n- Kênh: Telegram ({user_name})\n{formatted_lead}"
            await context.bot.send_message(chat_id=ADMIN_CHAT_ID, text=alert_text)

    # Tách tên file ảnh từ cả thẻ [GUI_ANH: ...] lẫn định dạng Markdown ![...](...)
    tag_images = re.findall(r'\[GUI_ANH:\s*([^\]]+)\]', raw_answer)
    md_images = re.findall(r'!\[[^\]]*\]\(([^)]+)\)', raw_answer)
    image_files = list(dict.fromkeys([img.strip() for img in (tag_images + md_images)]))

    # Xóa sạch thẻ ẩn, chuỗi ảnh Markdown và dấu sao ** khỏi tin nhắn chữ
    clean_text = re.sub(r'\[LUU_KHACH:\s*[^\]]+\]', '', raw_answer)
    clean_text = re.sub(r'\[GUI_ANH:\s*[^\]]+\]', '', clean_text)
    clean_text = re.sub(r'!\[[^\]]*\]\([^)]+\)', '', clean_text)
    clean_text = clean_text.replace('**', '').strip()

    if clean_text:
        await update.message.reply_text(clean_text)

    for img_name in image_files[:2]:
        img_path = os.path.join("hinh_anh", img_name)
        if os.path.exists(img_path):
            with open(img_path, "rb") as photo:
                await update.message.reply_photo(photo=photo)


if __name__ == "__main__":
    app = ApplicationBuilder().token(os.getenv("TELEGRAM_TOKEN")).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    print("Bot Telegram AI Agent đang chạy 24/7...")
    app.run_polling()
