"""Open an existing Inkbook instance or serve it until the window closes."""
import webbrowser
from urllib.request import build_opener, ProxyHandler
from urllib.error import URLError

url = "http://127.0.0.1:5132/"
try:
    with build_opener(ProxyHandler({})).open(url, timeout=3) as response:
        if b"<title>Inkbook</title>" not in response.read():
            raise SystemExit("A different application is using port 5132.")
except URLError:
    import app
    from werkzeug.serving import make_server
    if not app.Path("Sample.pdf").exists():
        app.sheet()
    server = make_server("127.0.0.1", 5132, app.app, threaded=True)
    print("Keep this window open while using Inkbook at", url)
    webbrowser.open(url)
    server.serve_forever()
else:
    webbrowser.open(url)
