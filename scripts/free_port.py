"""Print the first free local port from 8501 to 8520 (used by run_app.bat)."""
import socket

for port in range(8501, 8521):
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) != 0:
            print(port)
            break
else:
    print(8501)
