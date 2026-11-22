import os
import httpx
from fastapi import FastAPI, Request, Response
from dotenv import load_dotenv
from rag_chain import get_bds_bot_with_memory, extract_phone_number

load_dotenv()
app = FastAPI()
bds_bot = get_bds_bot_with_memory()

FB_PAGE_TOKEN = os.getenv("FB_PAGE_ACCESS_TOKEN")
FB_VERIFY_TOKEN = os.getenv("FB_VERIFY_TOKEN")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
ADMIN_CHAT_ID = os.getenv("ADMIN_TELEGRAM_ID")

async def notify_admin_via_telegram(platform: str, user_id: str, phone: str, raw_msg: str):
    if not TELEGRAM_TOKEN or not ADMIN_CHAT_ID:
        return
    url = f"https://telegram.org{TELEGRAM_TOKEN}/sendMessage"
    alert_text = (
        f"🔥 KHÁCH HÀNG MỚI ĐỂ LẠI SĐT!\n"
        f"- Kênh: {platform}\n"
        f"- ID Khách: {user_id}\n"
        f"- SĐT: {phone}\n"
        f"- Tin nhắn gốc: {raw_msg}"
    )
    async with httpx.AsyncClient() as client:
        await client.post(url, json={"chat_id": ADMIN_CHAT_ID, "text": alert_text})

async def send_fb_message(recipient_id: str, text: str):
    url = "https://" + "graph.facebook.com" + "/v21.0/me/messages"
    payload = {
        "recipient": {"id": recipient_id},
        "message": {"text": text}
    }
    async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
        res = await client.post(url, params={"access_token": FB_PAGE_TOKEN}, json=payload)
        print("FB Response:", res.status_code, res.text)



# Bước 1: Facebook gọi GET để xác minh Webhook khi bạn cài đặt trên Meta
@app.get("/webhook")
async def verify_webhook(request: Request):
    params = request.query_params
    if params.get("hub.mode") == "subscribe" and params.get("hub.verify_token") == FB_VERIFY_TOKEN:
        return Response(content=params.get("hub.challenge"), media_type="text/plain")
    return Response(content="Verification failed", status_code=403)

@app.get("/")
@app.head("/")
def health_check():
    return {"status": "ok", "message": "Bot BDS dang hoat dong 24/7"}

# Bước 2: Facebook gọi POST mỗi khi có khách nhắn tin vào Fanpage
@app.post("/webhook")
async def handle_fb_webhook(request: Request):
    body = await request.json()
    if body.get("object") == "page":
        for entry in body.get("entry", []):
            for messaging_event in entry.get("messaging", []):
                sender_id = messaging_event.get("sender", {}).get("id")
                message_text = messaging_event.get("message", {}).get("text")

                if sender_id and message_text:
                    # 1. Kiểm tra xem khách có để lại SĐT không
                    phone = extract_phone_number(message_text)
                    if phone:
                        await notify_admin_via_telegram("Facebook Messenger", sender_id, phone, message_text)

                    # 2. Gọi AI trả lời kèm theo session_id riêng của từng khách
                    response = bds_bot.invoke(
                        {"input": message_text},
                        config={"configurable": {"session_id": f"fb_{sender_id}"}}
                    )
                    await send_fb_message(sender_id, response["answer"])

    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
