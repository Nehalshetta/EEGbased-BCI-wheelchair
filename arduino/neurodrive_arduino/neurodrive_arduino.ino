// Unoccupied bench prototype only. Verify wiring and cutoff before motor power.
const int ENA=5, ENB=6, IN1=7, IN2=8, IN3=9, IN4=10;
const int MOTOR_SPEED=200, TURN_SPEED=0;
const unsigned long COMMAND_TIMEOUT_MS=500;
unsigned long lastCommandTime=0;
char currentCommand='X';
void stopMotors(){
  analogWrite(ENA,0); analogWrite(ENB,0);
  digitalWrite(IN1,LOW); digitalWrite(IN2,LOW); digitalWrite(IN3,LOW); digitalWrite(IN4,LOW);
  currentCommand='X';
}
void drive(int left,int right,bool forward){
  forward = !forward;
  analogWrite(ENA,0); analogWrite(ENB,0);
  digitalWrite(IN1,forward?LOW:HIGH);
  digitalWrite(IN2,forward?HIGH:LOW);
  digitalWrite(IN3,forward?HIGH:LOW); digitalWrite(IN4,forward?LOW:HIGH);
  analogWrite(ENA,left); analogWrite(ENB,right);
}
void handleCommand(char c){
  c=toupper(c); if(c=='\n'||c=='\r'||c==' ') return;
  Serial.print("Received: ");
  Serial.println(c);
  lastCommandTime=millis(); if(c==currentCommand) return;
  switch(c){
    case 'W': drive(MOTOR_SPEED,MOTOR_SPEED,true); break;
    case 'S': drive(MOTOR_SPEED,MOTOR_SPEED,false); break;
    case 'A': drive(TURN_SPEED,MOTOR_SPEED,true); break;
    case 'D': drive(MOTOR_SPEED,TURN_SPEED,true); break;
    default: stopMotors(); return;
  }
  currentCommand=c;
}
void setup(){
  pinMode(ENA,OUTPUT); pinMode(ENB,OUTPUT); pinMode(IN1,OUTPUT); pinMode(IN2,OUTPUT); pinMode(IN3,OUTPUT); pinMode(IN4,OUTPUT);
  stopMotors(); Serial.begin(9600);
  Serial.println("NeuroDrive Ready!");
}
void loop(){
  while(Serial.available()>0) handleCommand(Serial.read());
  if(millis()-lastCommandTime>=COMMAND_TIMEOUT_MS) stopMotors();
}
