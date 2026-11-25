import os
import re
import httpx
from fastapi import FastAPI, Request, Response
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from rag_chain import get_bds_bot_with_memory, extract_phone_number

load_dotenv()
app = FastAPI()

# Mở công khai thư mục hinh_anh để Facebook có thể tải ảnh gửi cho khách
os.makedirs("hinh_anh", exist_ok=True)
app.mount("/images", StaticFiles(directory="hinh_anh"), name="images")

bds_bot = get_bds_bot_with_memory()
FB_PAGE_TOKEN = os.getenv("FB_PAGE_ACCESS_TOKEN")
FB_VERIFY_TOKEN = os.getenv("FB_VERIFY_TOKEN")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
ADMIN_CHAT_ID = os.getenv("ADMIN_TELEGRAM_ID")
PUBLIC_URL = os.getenv("PUBLIC_URL", "").rstrip("/")

FB_GRAPH_URL = "https://" + "graph.facebook.com" + "/v21.0/me/messages"
TG_API_URL = "https://" + "api.telegram.org" + f"/bot{TELEGRAM_TOKEN}/sendMessage"

async def notify_admin_via_telegram(platform: str, user_id: str, phone: str, raw_msg: str):
    """Đẩy thông báo khách để lại SĐT trên Facebook về Telegram của Admin"""
    if not TELEGRAM_TOKEN or not ADMIN_CHAT_ID:
        return
    alert_text = (
        f"🔥 KHÁCH HÀNG MỚI ĐỂ LẠI SĐT!\n"
        f"- Kênh: {platform}\n"
        f"- ID Khách: {user_id}\n"
        f"- SĐT: {phone}\n"
        f"- Tin nhắn gốc: {raw_msg}"
    )
    async with httpx.AsyncClient(timeout=20.0, trust_env=False) as client:
        await client.post(TG_API_URL, json={"chat_id": ADMIN_CHAT_ID, "text": alert_text})

async def send_fb_message(recipient_id: str, text: str):
    payload = {"recipient": {"id": recipient_id}, "message": {"text": text}}
    async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
        res = await client.post(FB_GRAPH_URL, params={"access_token": FB_PAGE_TOKEN}, json=payload)
        print("FB Text Response:", res.status_code, res.text)

async def send_fb_image(recipient_id: str, image_url: str):
    payload = {
        "recipient": {"id": recipient_id},
        "message": {
            "attachment": {
                "type": "image",
                "payload": {"url": image_url, "is_reusable": True}
            }
        }
    }
    async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
        res = await client.post(FB_GRAPH_URL, params={"access_token": FB_PAGE_TOKEN}, json=payload)
        print("FB Image Response:", res.status_code, res.text)


# Route kiểm tra sức khỏe cho UptimeRobot (chống ngủ đông Render)
@app.get("/")
@app.head("/")
def health_check():
    return {"status": "ok", "message": "Bot BDS dang hoat dong 24/7"}


# API xác minh Webhook với Meta
@app.get("/webhook")
async def verify_webhook(request: Request):
    params = request.query_params
    if params.get("hub.mode") == "subscribe" and params.get("hub.verify_token") == FB_VERIFY_TOKEN:
        return Response(content=params.get("hub.challenge"), media_type="text/plain")
    return Response(content="Verification failed", status_code=403)


# API nhận và trả lời tin nhắn từ khách hàng Facebook Messenger
@app.post("/webhook")
async def handle_fb_webhook(request: Request):
    body = await request.json()
    if body.get("object") == "page":
        for entry in body.get("entry", []):
            for messaging_event in entry.get("messaging", []):
                sender_id = messaging_event.get("sender", {}).get("id")
                message_text = messaging_event.get("message", {}).get("text")

                if sender_id and message_text:
                    # 1. Bắt SĐT báo về Telegram Admin
                    phone = extract_phone_number(message_text)
                    if phone:
                        await notify_admin_via_telegram("Facebook Messenger", sender_id, phone, message_text)

                    # 2. Gọi AI xử lý câu hỏi kèm lịch sử hội thoại
                    response = bds_bot.invoke(
                        {"input": message_text},
                        config={"configurable": {"session_id": f"fb_{sender_id}"}}
                    )
                    raw_answer = response["answer"]

                    # 3. Tách thẻ ảnh, xóa các thẻ ẩn & ký tự Markdown khỏi tin nhắn chữ
                    image_files = re.findall(r'\[GUI_ANH:\s*([^\]]+)\]', raw_answer)
                    clean_text = re.sub(r'\[GUI_ANH:\s*[^\]]+\]', '', raw_answer)
                    clean_text = re.sub(r'\[LUU_KHACH:.*?\]', '', clean_text, flags=re.DOTALL)
                    clean_text = re.sub(r'!\[.*?\]\(.*?\)', '', clean_text).replace("**", "").strip()

                    if clean_text:
                        await send_fb_message(sender_id, clean_text)

                    # 4. Gửi hình ảnh thật qua Facebook API (tối đa 2 ảnh)
                    if PUBLIC_URL:
                        for img_name in image_files[:2]:
                            img_path = os.path.join("hinh_anh", img_name.strip())
                            if os.path.exists(img_path):
                                await send_fb_image(sender_id, f"{PUBLIC_URL}/images/{img_name.strip()}")
    
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
