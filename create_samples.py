import os
from PIL import Image, ImageDraw, ImageFont

def generate_sample_images():
    os.makedirs("samples", exist_ok=True)
    
    classes_info = [
        ("airplane", "✈️", (135, 206, 235), (255, 255, 255)),
        ("automobile", "🚗", (220, 53, 69), (255, 255, 255)),
        ("bird", "🐦", (40, 167, 69), (255, 255, 255)),
        ("cat", "🐱", (255, 193, 7), (33, 37, 41)),
        ("deer", "🦌", (139, 69, 19), (255, 255, 255)),
        ("dog", "🐶", (253, 126, 20), (255, 255, 255)),
        ("frog", "🐸", (34, 139, 34), (255, 255, 255)),
        ("horse", "🐴", (160, 82, 45), (255, 255, 255)),
        ("ship", "🚢", (0, 105, 148), (255, 255, 255)),
        ("truck", "🚚", (108, 117, 125), (255, 255, 255))
    ]
    
    for cls_name, emoji, bg_color, fg_color in classes_info:
        img = Image.new("RGB", (128, 128), color=bg_color)
        draw = ImageDraw.Draw(img)
        
        # Draw a stylized icon / label box
        draw.rectangle([10, 10, 118, 118], outline=fg_color, width=3)
        draw.text((64, 64), cls_name.upper(), fill=fg_color, anchor="mm")
        
        save_path = os.path.join("samples", f"{cls_name}.png")
        img.save(save_path)
        print(f"Generated sample: {save_path}")

if __name__ == "__main__":
    generate_sample_images()
