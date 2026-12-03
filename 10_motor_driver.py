import serial
import time

class MotorDriver:

    def __init__(self, port="COM3", mock=True):
        self.mock = mock
        self.arduino = None

        if not mock:
            self.arduino = serial.Serial(
                port, 9600, timeout=1,
                write_timeout=0.2
            )
            time.sleep(2)
            self.stop()

    def send(self, command):
        if command not in ["W", "A", "D", "X"]:
            command = "X"

        if self.mock:
            print(f"Motor command: {command}")
        else:
            self.arduino.write(command.encode())

    def stop(self):
        self.send("X")

    def close(self):
        try:
            self.stop()
        finally:
            if self.arduino is not None:
                self.arduino.close()