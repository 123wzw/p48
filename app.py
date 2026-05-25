import os
import torch
import gradio as gr
from PIL import Image
from torchvision import transforms

from model import CaptchaCNN
from dataset import generate_captcha

MODEL_PATH = "checkpoints/best_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    model = CaptchaCNN(num_chars=4, num_classes=10)
    if os.path.exists(MODEL_PATH):
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"已加载模型 (epoch={checkpoint['epoch']}, val_loss={checkpoint['val_loss']:.4f})")
    else:
        print(f"警告: 未找到模型权重 {MODEL_PATH}，使用随机初始化模型")
    model.to(DEVICE)
    model.eval()
    return model


model = load_model()

transform = transforms.Compose([
    transforms.Resize((60, 160)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])


def predict_image(img):
    if img is None:
        return "请先上传或生成一张验证码图片", {}

    if isinstance(img, str):
        img = Image.open(img).convert("RGB")
    elif isinstance(img, Image.Image):
        img = img.convert("RGB")
    else:
        return "不支持的图片格式", {}

    if img.size != (160, 60):
        img = img.resize((160, 60), Image.BILINEAR)

    tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor)
        probs = [torch.softmax(out, dim=1) for out in outputs]

    preds = []
    confidence = {}
    for i, p in enumerate(probs):
        digit = torch.argmax(p, dim=1).item()
        prob = p[0, digit].item()
        preds.append(str(digit))
        confidence[f"第{i+1}位: {digit}"] = round(prob * 100, 2)

    result = "".join(preds)
    conf_label = {f"第{i+1}位": v for i, (k, v) in enumerate(confidence.items())}
    return result, conf_label


def generate_and_predict():
    img, label = generate_captcha()
    result, confidence = predict_image(img)
    return img, label, result, confidence


with gr.Blocks(
    title="验证码识别演示",
    theme=gr.themes.Soft(),
    css="""
    .footer {text-align: center; color: #999; font-size: 12px; margin-top: 20px;}
    .result-text {font-size: 32px; font-weight: bold; text-align: center; letter-spacing: 10px;}
    .big-button {height: 60px; font-size: 18px !important;}
    """
) as demo:
    gr.Markdown("""
    # 🔢 4位数字验证码识别
    基于 PyTorch CNN 模型 · 支持上传图片或一键生成测试
    """)

    with gr.Tab("📤 上传图片"):
        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(
                    label="上传验证码图片",
                    type="pil",
                    height=200,
                    sources=["upload", "clipboard"],
                )
                btn_predict = gr.Button("🔍 识别验证码", variant="primary", elem_classes=["big-button"])

            with gr.Column(scale=1):
                result_upload = gr.Textbox(
                    label="识别结果",
                    elem_classes=["result-text"],
                    interactive=False,
                )
                conf_upload = gr.Label(label="每位数字置信度 (%)")

        btn_predict.click(
            fn=predict_image,
            inputs=input_image,
            outputs=[result_upload, conf_upload],
        )

    with gr.Tab("🎲 生成测试"):
        with gr.Row():
            with gr.Column(scale=1):
                btn_generate = gr.Button("🎲 生成新验证码", variant="secondary", elem_classes=["big-button"])
                gen_image = gr.Image(label="生成的验证码", type="pil", height=200)
                true_label = gr.Textbox(label="真实标签（供参考）", interactive=False)

            with gr.Column(scale=1):
                result_gen = gr.Textbox(
                    label="识别结果",
                    elem_classes=["result-text"],
                    interactive=False,
                )
                conf_gen = gr.Label(label="每位数字置信度 (%)")

        btn_generate.click(
            fn=generate_and_predict,
            outputs=[gen_image, true_label, result_gen, conf_gen],
        )

    gr.Markdown("""
    <div class="footer">
    模型: CaptchaCNN · 4位数字识别 · 训练准确率 ~98%+
    </div>
    """)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )