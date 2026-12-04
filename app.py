# -*- coding: utf-8 -*-
"""
Nüvis v1.0.0
============
Matbu Osmanlıca Belgeler İçin Yapay Zekâ Okuma ve Çeviri Platformu.

Kullanım:
    python app.py
Tarayıcı:
    http://localhost:8000
"""

from nuvis_arayuz import app, load_engines
import uvicorn

if __name__ == "__main__":
    load_engines()
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
