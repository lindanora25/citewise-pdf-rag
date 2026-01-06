from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def build_sample_pdf(out_path: str):
    c = canvas.Canvas(out_path, pagesize=letter)
    width, height = letter

    def page_title(text):
        c.setFont("Helvetica-Bold", 16)
        c.drawString(72, height - 72, text)
        c.setFont("Helvetica", 11)

    # Page 1
    page_title("Acme Retail - Customer Handbook (Sample PDF)")
    y = height - 110
    lines = [
        "This is a synthetic, portfolio-safe document used for QA + summarization demos.",
        "",
        "Support",
        "• Support email: support@acme-retail.example",
        "• Support hours: Monday–Friday, 9:00 AM–5:00 PM Eastern Time",
        "",
        "Shipping",
        "• Standard shipping: 3–5 business days",
        "• Express shipping: 1–2 business days",
        "",
        "Returns & Refunds",
        "• Return window: 30 days from delivery date",
        "• Items must be unused and in original packaging",
        "• Refunds are issued to the original payment method within 5–10 business days",
    ]
    c.setFont("Helvetica", 11)
    for line in lines:
        if line == "":
            y -= 12
            continue
        if line in {"Support", "Shipping", "Returns & Refunds"}:
            c.setFont("Helvetica-Bold", 12)
            c.drawString(72, y, line)
            c.setFont("Helvetica", 11)
            y -= 16
        else:
            c.drawString(72, y, line)
            y -= 14
    c.showPage()

    # Page 2
    page_title("Acme Retail - Product Notes (Sample PDF)")
    y = height - 110
    lines2 = [
        "Featured products:",
        "• TrailRunner Shoes: lightweight shoes for everyday walking and running.",
        "• CloudSoft Hoodie: mid-weight hoodie with fleece lining.",
        "• MetroPack Backpack: 18L backpack with laptop sleeve and water bottle pocket.",
        "",
        "Warranty",
        "• TrailRunner Shoes: 6-month manufacturing defect warranty",
        "• CloudSoft Hoodie: 90-day warranty",
        "• MetroPack Backpack: 1-year warranty",
        "",
        "Privacy",
        "• We do not sell customer data.",
        "• We store order history for up to 24 months for support and returns processing.",
    ]
    c.setFont("Helvetica", 11)
    for line in lines2:
        if line == "":
            y -= 12
            continue
        if line in {"Warranty", "Privacy"}:
            c.setFont("Helvetica-Bold", 12)
            c.drawString(72, y, line)
            c.setFont("Helvetica", 11)
            y -= 16
        else:
            c.drawString(72, y, line)
            y -= 14
    c.showPage()

    c.save()


if __name__ == "__main__":
    build_sample_pdf("data/sample_pdfs/acme_handbook_sample.pdf")
    print("Wrote data/sample_pdfs/acme_handbook_sample.pdf")
