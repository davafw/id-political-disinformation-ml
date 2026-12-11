import re
import markdown

with open("README.md", "r", encoding="utf-8") as f:
    md_text = f.read()

# Ubah teks menjadi HTML (mendukung tabel & blok kode)
html_body = markdown.markdown(
    md_text,
    extensions=["tables", "fenced_code", "sane_lists"]
)

# Percantik checkbox [x] dan [ ]
html_body = html_body.replace("<li>[x] ", '<li class="chk">&#9745; ')
html_body = html_body.replace("<li>[ ] ", '<li class="chk">&#9744; ')

# Deteksi otomatis tabel yang lebar (>= 8 kolom) agar font-nya diperkecil dan tidak terpotong
def mark_wide_tables(match):
    table_html = match.group(0)
    header_match = re.search(r"<thead>.*?</thead>", table_html, re.DOTALL)
    if header_match:
        col_count = header_match.group(0).count("<th")
        if col_count >= 8:
            return table_html.replace("<table>", '<table class="wide-table">', 1)
    return table_html

html_body = re.sub(r"<table>.*?</table>", mark_wide_tables, html_body, flags=re.DOTALL)

full_html = f"""<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8">
  <title>Laporan Lengkap Proyek Data Science — Dava & Kunni</title>
  <script>
    window.MathJax = {{
      tex: {{ inlineMath: [['$', '$'], ['\\\\(', '\\\\)']] }}
    }};
  </script>
  <script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
  <style>
    @page {{
      size: A4 portrait;
      margin: 16mm 14mm;
    }}
    * {{
      box-sizing: border-box;
    }}
    body {{
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 10pt;
      line-height: 1.55;
      color: #1E293B;
      max-width: 100%;
      margin: 0 auto;
    }}
    h1, h2, h3, h4 {{
      color: #0F172A;
      break-after: avoid;
      page-break-after: avoid;
    }}
    h2 {{
      border-bottom: 2px solid #0B5ED7;
      padding-bottom: 4px;
      margin-top: 22px;
      font-size: 13.5pt;
      color: #0B5ED7;
    }}
    h3 {{
      margin-top: 16px;
      font-size: 11.5pt;
    }}
    h4 {{
      margin-top: 12px;
      font-size: 10.5pt;
    }}
    p, li {{
      text-align: justify;
    }}
    li.chk {{
      list-style: none;
      margin-left: -18px;
    }}
    /* ANTI GAMBAR KEPOTONG */
    img {{
      display: block;
      max-width: 96%;
      max-height: 110mm;
      width: auto;
      height: auto;
      margin: 10px auto;
      border: 1px solid #E2E8F0;
      border-radius: 6px;
      padding: 4px;
      background: #FFFFFF;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    /* ANTI TABEL KEPOTONG */
    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 10px 0 14px 0;
      font-size: 8.3pt;
      table-layout: auto;
      word-wrap: break-word;
      overflow-wrap: anywhere;
    }}
    table.wide-table {{
      font-size: 6.4pt;
    }}
    table.wide-table th, table.wide-table td {{
      padding: 3px 3px;
      text-align: center;
    }}
    table.wide-table td:first-child {{
      text-align: left;
    }}
    thead {{
      display: table-header-group;
    }}
    tr {{
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    th {{
      background-color: #0B5ED7;
      color: #FFFFFF;
      font-weight: 600;
      padding: 6px 6px;
      border: 1px solid #CBD5E1;
      text-align: left;
    }}
    td {{
      padding: 5px 6px;
      border: 1px solid #CBD5E1;
      vertical-align: top;
    }}
    tbody tr:nth-child(even) {{
      background-color: #F8FAFC;
    }}
    /* ANTI BLOK KODE MELUBER KE KANAN */
    pre {{
      background-color: #F1F5F9;
      border: 1px solid #CBD5E1;
      border-left: 4px solid #0B5ED7;
      border-radius: 6px;
      padding: 8px 10px;
      font-family: Consolas, "Courier New", monospace;
      font-size: 7.5pt;
      line-height: 1.35;
      white-space: pre-wrap;
      word-break: break-word;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    code {{
      font-family: Consolas, "Courier New", monospace;
      font-size: 8.5pt;
      background-color: #F1F5F9;
      padding: 1px 4px;
      border-radius: 3px;
    }}
    pre code {{
      background: none;
      padding: 0;
      font-size: 7.5pt;
    }}
    blockquote {{
      border-left: 4px solid #94A3B8;
      background-color: #F8FAFC;
      padding: 6px 12px;
      margin: 10px 0;
      color: #475569;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    hr {{
      border: none;
      border-top: 1px solid #CBD5E1;
      margin: 18px 0;
    }}
  </style>
</head>
<body>
{html_body}
</body>
</html>
"""

with open("laporan_lengkap.html", "w", encoding="utf-8") as f:
    f.write(full_html)

print("Berhasil! Buka file 'laporan_lengkap.html' di Chrome/Edge lalu tekan Ctrl+P -> Save as PDF.")