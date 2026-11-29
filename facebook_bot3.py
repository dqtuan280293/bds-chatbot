""" 
Thêm khai thác khu vực, tự động lưu khách hàng (save_lead_to_csv) và xóa thẻ ẩn/Markdown
 """

import os
import re
import httpx
from fastapi import FastAPI, Request, Response
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from rag_chain import get_bds_bot_with_memory, extract_phone_number, save_lead_to_csv

load_dotenv()
app = FastAPI()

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

async def send_telegram_alert(alert_text: str):
    if not TELEGRAM_TOKEN or not ADMIN_CHAT_ID:
        return
    async with httpx.AsyncClient() as client:
        await client.post(TG_API_URL, json={"chat_id": ADMIN_CHAT_ID, "text": alert_text})


async def send_fb_message(recipient_id: str, text: str):
    payload = {"recipient": {"id": recipient_id}, "message": {"text": text}}
    async with httpx.AsyncClient() as client:
        await client.post(FB_GRAPH_URL, json=payload)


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
    async with httpx.AsyncClient() as client:
        await client.post(FB_GRAPH_URL, json=payload)


@app.get("/webhook")
async def verify_webhook(request: Request):
    params = request.query_params
    if params.get("hub.mode") == "subscribe" and params.get("hub.verify_token") == FB_VERIFY_TOKEN:
        return Response(content=params.get("hub.challenge"), media_type="text/plain")
    return Response(content="Verification failed", status_code=403)


@app.post("/webhook")
async def handle_fb_webhook(request: Request):
    body = await request.json()
    if body.get("object") == "page":
        for entry in body.get("entry", []):
            for messaging_event in entry.get("messaging", []):
                sender_id = messaging_event.get("sender", {}).get("id")
                message_text = messaging_event.get("message", {}).get("text")

                if sender_id and message_text:
                    response = bds_bot.invoke(
                        {"input": message_text},
                        config={"configurable": {"session_id": f"fb_{sender_id}"}}
                    )
                    raw_answer = response["output"]

                    lead_match = re.search(r'\[LUU_KHACH:\s*([^\]]+)\]', raw_answer)
                    phone_fallback = extract_phone_number(message_text)

                    if lead_match:
                        lead_data = lead_match.group(1)
                        formatted_lead, is_updated, is_existing = save_lead_to_csv("Facebook Messenger", sender_id, lead_data)
                        if is_updated:
                            title = "🔄 CẬP NHẬT THÔNG TIN KHÁCH HÀNG!" if is_existing else "🔥 CÓ KHÁCH HÀNG MỚI!"
                            await send_telegram_alert(f"{title}\n- Kênh: Facebook (ID: {sender_id})\n{formatted_lead}")
                    elif phone_fallback:
                        formatted_lead, is_updated, is_existing = save_lead_to_csv(
                            "Facebook Messenger", sender_id, f"Chưa cung cấp | {phone_fallback} | Chưa cung cấp | {message_text}"
                        )
                        if is_updated:
                            title = "🔄 CẬP NHẬT SĐT KHÁCH HÀNG!" if is_existing else "🔥 KHÁCH HÀNG MỚI ĐỂ LẠI SĐT!"
                            await send_telegram_alert(f"{title}\n- Kênh: Facebook (ID: {sender_id})\n{formatted_lead}")

                    tag_images = re.findall(r'\[GUI_ANH:\s*([^\]]+)\]', raw_answer)
                    md_images = re.findall(r'!\[[^\]]*\]\(([^)]+)\)', raw_answer)
                    image_files = list(dict.fromkeys([img.strip() for img in (tag_images + md_images)]))

                    clean_text = re.sub(r'\[LUU_KHACH:\s*[^\]]+\]', '', raw_answer)
                    clean_text = re.sub(r'\[GUI_ANH:\s*[^\]]+\]', '', clean_text)
                    clean_text = re.sub(r'!\[[^\]]*\]\([^)]+\)', '', clean_text)
                    clean_text = clean_text.replace('**', '').strip()

                    if clean_text:
                        await send_fb_message(sender_id, clean_text)

                    if PUBLIC_URL:
                        for img_name in image_files[:2]:
                            img_path = os.path.join("hinh_anh", img_name)
                            if os.path.exists(img_path):
                                await send_fb_image(sender_id, f"{PUBLIC_URL}/images/{img_name}")

    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
