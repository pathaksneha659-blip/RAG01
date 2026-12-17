"""Generate the small, synthetic PDFs used by the evaluation dataset."""

from pathlib import Path

import fitz

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "sample_pdfs"

SAMPLE_DOCUMENTS = {
    "sample_employee_handbook.pdf": [
        ("Leave", "Employees receive 18 paid vacation days each calendar year."),
        ("Sick leave", "Employees receive 10 paid sick-leave days each calendar year."),
        ("Remote work", "Remote employees must attend the weekly team meeting on Monday."),
        ("Expenses", "Expense reports must be submitted within 30 days of purchase."),
        ("Learning", "The company reimburses up to 600 dollars per year for approved courses."),
        ("Parental leave", "New parents may take 12 weeks of paid parental leave."),
        ("Equipment", "Employees may request a laptop replacement every four years."),
        ("Work hours", "The standard office hours are 9 AM to 5 PM, Monday through Friday."),
        ("Security", "Employees must report a lost company device to IT within one hour."),
        ("Holidays", "The office is closed on the first Monday of September."),
    ],
    "sample_it_guide.pdf": [
        ("Password policy", "Company passwords must contain at least 14 characters."),
        ("Multi-factor authentication", "Multi-factor authentication is required for email access."),
        ("Support", "The IT help desk is open from 8 AM to 6 PM on weekdays."),
        ("Backups", "Team folders are backed up every night at 11 PM."),
        ("Software", "Employees need manager approval before installing new software."),
        ("Wi-Fi", "Visitors should connect to the network named Guest-WiFi."),
        ("Phishing", "Suspicious email should be forwarded to security@example.test."),
        ("VPN", "A company VPN is required when accessing internal tools off-site."),
        ("Screen lock", "Company laptops automatically lock after five minutes of inactivity."),
        ("Account access", "Managers must request account removal when a worker leaves."),
    ],
}


def create_sample_pdfs(output_dir: Path = OUTPUT_DIR) -> list[Path]:
    """Write one clearly labeled fact to each PDF page and return the file paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for filename, pages in SAMPLE_DOCUMENTS.items():
        pdf = fitz.open()
        for heading, fact in pages:
            page = pdf.new_page()
            page.insert_text((72, 72), heading, fontsize=18)
            page.insert_textbox(
                fitz.Rect(72, 110, 520, 250),
                fact,
                fontsize=12,
            )
        destination = output_dir / filename
        pdf.save(destination)
        pdf.close()
        created.append(destination)
    return created


if __name__ == "__main__":
    for pdf_path in create_sample_pdfs():
        print(f"Created {pdf_path}")
