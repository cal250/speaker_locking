#define USE_US_TIMER
#include <ESP8266WiFi.h>
#include <PubSubClient.h>
#include <Servo.h>

// Wi-Fi settings
const char* WIFI_SSID = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

// MQTT settings (use PC LAN IP, not 127.0.0.1)
const char* MQTT_SERVER = "10.12.75.124";
const uint16_t MQTT_PORT = 1883;
const char* MQTT_TOPIC = "bankai/sambonzakura/movement";
const char* MQTT_CLIENT_ID = "bankai-sambonzakura-servo";

// Servo configuration
const uint8_t SERVO_PIN = 14; // D5
const int SERVO_MIN_ANGLE = 0;
const int SERVO_MAX_ANGLE = 180;
const int SERVO_CENTER_ANGLE = 90;
const int TRACK_STEP = 1;
const int SEARCH_STEP = 1;
const unsigned long TRACK_INTERVAL_MS = 70;
const unsigned long SEARCH_INTERVAL_MS = 95;
const unsigned long COMMAND_TIMEOUT_MS = 60000;

const bool REVERSE_SERVO = true;

enum MovementCommand {
  CMD_IDLE,
  CMD_LEFT,
  CMD_RIGHT,
  CMD_CENTER,
  CMD_SEARCH
};

WiFiClient wifiClient;
PubSubClient mqttClient(wifiClient);
Servo panServo;

MovementCommand currentCommand = CMD_IDLE;
MovementCommand lastTrackCommand = CMD_IDLE;
int servoAngle = SERVO_CENTER_ANGLE;
int sweepDirection = 1;
bool searchTowardMax = true;
unsigned long lastMoveAt = 0;
unsigned long lastReconnectAttempt = 0;
unsigned long lastCommandAt = 0;

// --- Core Logic ---

void setServoAngle(int angle) {
  angle = constrain(angle, SERVO_MIN_ANGLE, SERVO_MAX_ANGLE);
  servoAngle = angle;
  panServo.write(servoAngle);
}

void applyTrackingStep(int logicalDirection) {
  int direction = REVERSE_SERVO ? -logicalDirection : logicalDirection;
  setServoAngle(servoAngle + (direction * TRACK_STEP));
}

void beginSearchSweep() {
  // Use absolute angle targets so bounce works regardless of REVERSE_SERVO.
  int mid = (SERVO_MIN_ANGLE + SERVO_MAX_ANGLE) / 2;
  if (servoAngle >= SERVO_MAX_ANGLE - 1) {
    searchTowardMax = false;
  } else if (servoAngle <= SERVO_MIN_ANGLE + 1) {
    searchTowardMax = true;
  } else {
    searchTowardMax = (servoAngle < mid);
  }
}

MovementCommand parseCommand(String message) {
  message.trim();
  message.toUpperCase();

  // Strip "CMD_" prefix if the user types it in Serial
  if (message.startsWith("CMD_")) {
    message = message.substring(4);
  }

  if (message == "LEFT") return CMD_LEFT;
  if (message == "RIGHT") return CMD_RIGHT;
  if (message == "CENTER") return CMD_CENTER;
  if (message == "SEARCH") return CMD_SEARCH;
  return CMD_IDLE;
}

// --- Inputs (MQTT & Serial) ---

void mqttCallback(char* topic, byte* payload, unsigned int length) {
  String message = "";
  for (unsigned int i = 0; i < length; i++) {
    message += (char)payload[i];
  }

  MovementCommand parsed = parseCommand(message);
  if (parsed == CMD_SEARCH && currentCommand != CMD_SEARCH) {
    beginSearchSweep();
  }
  currentCommand = parsed;
  if (parsed == CMD_LEFT || parsed == CMD_RIGHT) {
    lastTrackCommand = parsed;
    sweepDirection = (parsed == CMD_LEFT) ? -1 : 1;
  }
  lastCommandAt = millis();

  Serial.print("[MQTT] Topic=");
  Serial.print(topic);
  Serial.print(" Received: ");
  Serial.println(message);
}

void handleSerial() {
  if (Serial.available() > 0) {
    String input = Serial.readStringUntil('\n');
    MovementCommand newCmd = parseCommand(input);
    
    // Only update if it's a valid movement command to avoid accidental idles
    if (newCmd != CMD_IDLE || input.indexOf("IDLE") >= 0) {
      currentCommand = newCmd;
      lastCommandAt = millis();
      Serial.print("[SERIAL] Executing: ");
      Serial.println(input);
    }
  }
}

// --- Networking ---

void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;

  Serial.print("[WiFi] Connecting");
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 10000) {
    delay(500);
    Serial.print(".");
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("\n[WiFi] Connected, IP=");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("\n[WiFi] Failed — check WIFI_SSID / WIFI_PASSWORD in firmware");
  }
}

bool connectMqtt() {
  if (mqttClient.connected()) return true;

  if (millis() - lastReconnectAttempt < 5000) return false;
  lastReconnectAttempt = millis();

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("[MQTT] Skipped — WiFi not connected");
    return false;
  }

  Serial.print("[MQTT] Connecting to ");
  Serial.print(MQTT_SERVER);
  Serial.print(":");
  Serial.print(MQTT_PORT);
  Serial.print(" from ");
  Serial.print(WiFi.localIP());
  Serial.print(" ... ");
  if (!mqttClient.connect(MQTT_CLIENT_ID)) {
    int rc = mqttClient.state();
    Serial.print("Failed, rc=");
    Serial.println(rc);
    if (rc == -2) {
      Serial.println("[MQTT] rc=-2: TCP failed. Broker must listen on LAN (0.0.0.0:1883), not only 127.0.0.1.");
      Serial.println("[MQTT] On PC run: scripts\\start_broker.ps1  (or setup_mosquitto.ps1 as Admin)");
    }
    return false;
  }

  Serial.println(" Connected");
  mqttClient.subscribe(MQTT_TOPIC);
  return true;
}

// --- Servo Handling ---

void handleServo() {
  unsigned long now = millis();

  // Only stop motion after a longer silence to avoid jitter between MQTT updates.
  if ((now - lastCommandAt) > COMMAND_TIMEOUT_MS) {
    currentCommand = CMD_IDLE;
  }

  // CENTER = stop panning and hold current angle (do not snap to SERVO_CENTER_ANGLE).
  if (currentCommand == CMD_CENTER) {
    currentCommand = CMD_IDLE;
    return;
  }

  if (currentCommand == CMD_SEARCH) {
    if (now - lastMoveAt < SEARCH_INTERVAL_MS) return;
    lastMoveAt = now;
    lastCommandAt = now;

    int nextAngle = servoAngle;
    if (searchTowardMax) {
      nextAngle += SEARCH_STEP;
      if (nextAngle >= SERVO_MAX_ANGLE) {
        nextAngle = SERVO_MAX_ANGLE;
        searchTowardMax = false;
      }
    } else {
      nextAngle -= SEARCH_STEP;
      if (nextAngle <= SERVO_MIN_ANGLE) {
        nextAngle = SERVO_MIN_ANGLE;
        searchTowardMax = true;
      }
    }
    setServoAngle(nextAngle);
    return;
  }

  // Tracking Logic (LEFT/RIGHT)
  if (currentCommand != CMD_LEFT && currentCommand != CMD_RIGHT) return;
  if (now - lastMoveAt < TRACK_INTERVAL_MS) return;
  lastMoveAt = now;
  lastCommandAt = now;

  if (currentCommand == CMD_LEFT) applyTrackingStep(-1);
  else if (currentCommand == CMD_RIGHT) applyTrackingStep(1);
}

// --- Main ---

void setup() {
  Serial.begin(115200);
  delay(10);
  Serial.println("\n[SYS] bankai/sambonzakura Face-Servo Initializing...");

  panServo.attach(SERVO_PIN);
  setServoAngle(SERVO_CENTER_ANGLE);

  mqttClient.setServer(MQTT_SERVER, MQTT_PORT);
  mqttClient.setCallback(mqttCallback);

  connectWiFi();
  lastCommandAt = millis();
}

void loop() {
  // Ensure connectivity
  if (WiFi.status() != WL_CONNECTED) connectWiFi();
  if (!mqttClient.connected()) connectMqtt();
  
  mqttClient.loop();
  handleSerial(); // New: Listen for Serial Monitor commands
  handleServo();
  
  yield();
}
