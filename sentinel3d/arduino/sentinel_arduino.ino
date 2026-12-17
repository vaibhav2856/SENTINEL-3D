// SENTINEL 3D cloud/browser bridge firmware
// Serial protocol at 9600 baud:
// 0 = clear; 1 = known; 2 = unknown; 3 = both known and unknown are present
// LED on D9, active buzzer on D8 (5 seconds), servo gate on D6.
#include <Servo.h>

const int BUZZER_PIN = 8;
const int LED_PIN = 9;
const unsigned long BUZZ_MS = 5000;
const int SERVO_PIN = 6;
const int HOME_ANGLE = 0;
const int OPEN_ANGLE = 90;
const unsigned long RETURN_DELAY_MS = 1500;
const unsigned long STEP_MS = 10;

Servo gate;
int angle = HOME_ANGLE;
int target = HOME_ANGLE;
bool returnPending = false;
unsigned long clearTime = 0;
unsigned long lastStep = 0;
unsigned long buzzStart = 0;
unsigned long lastUnknown = 0;
bool buzzing = false;
char lastCmd = '0';

void triggerBuzzer() {
  if (!buzzing || millis() - buzzStart >= BUZZ_MS) {
    digitalWrite(BUZZER_PIN, HIGH);
    buzzStart = millis();
    buzzing = true;
  }
  lastUnknown = millis();
}

void setup() {
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);
  digitalWrite(LED_PIN, LOW);
  gate.write(HOME_ANGLE);
  gate.attach(SERVO_PIN);
  Serial.begin(9600);
}

void loop() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c != '0' && c != '1' && c != '2' && c != '3') continue;

    if (c == '1') {
      digitalWrite(LED_PIN, HIGH);
      digitalWrite(BUZZER_PIN, LOW);
      buzzing = false;
      target = OPEN_ANGLE;
      returnPending = false;
    } else if (c == '2') {
      digitalWrite(LED_PIN, LOW);
      target = HOME_ANGLE;
      returnPending = false;
      if (lastCmd != '2' || millis() - lastUnknown > 1500) triggerBuzzer();
      else lastUnknown = millis();
    } else if (c == '3') {
      digitalWrite(LED_PIN, HIGH);
      target = OPEN_ANGLE;
      returnPending = false;
      if (lastCmd != '3' || millis() - lastUnknown > 1500) triggerBuzzer();
      else lastUnknown = millis();
    } else {
      digitalWrite(LED_PIN, LOW);
      digitalWrite(BUZZER_PIN, LOW);
      buzzing = false;
      if (!returnPending && target != HOME_ANGLE) {
        returnPending = true;
        clearTime = millis();
      }
    }

    if (c != lastCmd) Serial.println(c);
    lastCmd = c;
  }

  if (buzzing && millis() - buzzStart >= BUZZ_MS) {
    digitalWrite(BUZZER_PIN, LOW);
    buzzing = false;
  }
  if (returnPending && millis() - clearTime >= RETURN_DELAY_MS) {
    target = HOME_ANGLE;
    returnPending = false;
  }
  if (angle != target && millis() - lastStep >= STEP_MS) {
    lastStep = millis();
    angle += (target > angle) ? 1 : -1;
    gate.write(angle);
  }
}
