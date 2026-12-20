"""mock by default. serial communication is activated only by explicit."""
import time
class MotorDriver:
    def __init__(self, port='COM3', mock=True):
        self.mock=mock; self.arduino=None
        if not mock:
            import serial
            self.arduino=serial.Serial(port,9600,timeout=1,write_timeout=.2)
            try:
                time.sleep(2); self.stop()
            except BaseException:
                self.arduino.close(); raise
    def send(self,command):
        if command not in ('W','A','D','S','X'): command='X'
        if self.mock: print('Motor command:',command)
        else: self.arduino.write(command.encode('ascii'))
    def stop(self): self.send('X')
    def close(self):
        try: self.stop()
        finally:
            if self.arduino is not None: self.arduino.close()
