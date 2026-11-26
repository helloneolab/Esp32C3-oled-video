/**
 * ============================================================================
 * ESP32-C3 Super Mini — 0.96" 128x64 I2C OLED Full-Timeline Video Player
 * ============================================================================
 * - Full 1,012 frames @ native 24.000 FPS (Exact 42.167-second timeline)
 * - In-place XOR-Delta Skip + Repeat RLE decompressor (~543 KB Flash PROGMEM,
 *   fits in standard ESP32-C3 4MB partition scheme using only 1 KB of RAM!)
 * - Microsecond wall-clock sync (`micros()`) guarantees exact 42.167s playback
 *   with zero cumulative frame drift.
 * - Zero external library dependencies required by default (built-in high-speed
 *   1 MHz hardware I2C driver for SSD1306 & SH1106), plus optional one-flag
 *   support for Adafruit_SSD1306.
 *
 * WIRING (ESP32-C3 Super Mini -> 0.96" I2C OLED):
 *   OLED GND -> GND
 *   OLED VCC -> 3.3V
 *   OLED SDA -> GPIO 8  (or change OLED_SDA below to GPIO 4)
 *   OLED SCL -> GPIO 9  (or change OLED_SCL below to GPIO 5)
 * ============================================================================
 */

#include <Arduino.h>
#include <Wire.h>
#include "video_data.h"

// ----------------- HARDWARE & DISPLAY CONFIGURATION -------------------------
// Auto-scans (SDA=8, SCL=9), (SDA=4, SCL=5), (SDA=6, SCL=7), and (SDA=5, SCL=6)!
// Note: GPIO 4 (SDA) & GPIO 5 (SCL) are recommended on ESP32-C3 Super Mini
// because GPIO 8 & GPIO 9 are boot strapping pins (GPIO 9 is the BOOT button).
#define OLED_DEFAULT_SDA  8
#define OLED_DEFAULT_SCL  9
#define OLED_I2C_CLOCK    1000000UL // 1 MHz Fast-Mode Plus (use 400000UL if wires are long)

static uint8_t oled_i2c_addr = 0x3C; // Auto-detected (0x3C or 0x3D)

// Set to 0 for standard 0.96" SSD1306, or 1 if your module uses an SH1106 chip
#define OLED_IS_SH1106    0

// Set to 1 to use Adafruit_SSD1306 library instead of the built-in fast I2C driver
#define USE_ADAFRUIT_LIB  0

#if USE_ADAFRUIT_LIB
  #include <Adafruit_GFX.h>
  #include <Adafruit_SSD1306.h>
  Adafruit_SSD1306 display(VIDEO_WIDTH, VIDEO_HEIGHT, &Wire, -1);
#endif

// 1,024-byte row-major 1-bit frame buffer (128x64 / 8)
static uint8_t frame_buf[1024];

// Playback timeline tracking
static uint32_t playback_start_us = 0;
static uint16_t current_frame_idx = 0;

static bool probeOledPins(int sda_pin, int scl_pin) {
  Wire.end();
  Wire.begin(sda_pin, scl_pin);
  Wire.setClock(100000UL);
  const uint8_t addrs[2] = {0x3C, 0x3D};
  for (int i = 0; i < 2; i++) {
    Wire.beginTransmission(addrs[i]);
    if (Wire.endTransmission() == 0) {
      oled_i2c_addr = addrs[i];
      Wire.setClock(OLED_I2C_CLOCK);
      Serial.printf("Found OLED at 0x%02X on SDA=GPIO%d, SCL=GPIO%d\n",
                    oled_i2c_addr, sda_pin, scl_pin);
      return true;
    }
  }
  return false;
}

// ----------------- BUILT-IN FAST I2C SSD1306 / SH1106 DRIVER ----------------
#if !USE_ADAFRUIT_LIB
static void oledWriteCmd(uint8_t cmd) {
  Wire.beginTransmission(oled_i2c_addr);
  Wire.write(0x00);
  Wire.write(cmd);
  Wire.endTransmission();
}

static void oledInit() {
  const uint8_t init_cmds[] = {
    0xAE,             // Display OFF
    0xD5, 0xF0,       // Set oscillator frequency to max for tear-free 24fps
    0xA8, 0x3F,       // Set multiplex ratio (1 to 64)
    0xD3, 0x00,       // Set display offset = 0
    0x40,             // Set start line = 0
    0x8D, 0x14,       // Enable charge pump regulator
    0x20, 0x02,       // Page addressing mode (compatible with both SSD1306 & SH1106)
    0xA1,             // Segment re-map (col 127 mapped to SEG0)
    0xC8,             // COM output scan direction (remapped)
    0xDA, 0x12,       // COM pins hardware configuration
    0x81, 0xCF,       // Contrast control (high contrast for crisp dithering)
    0xD9, 0xF1,       // Pre-charge period
    0xDB, 0x40,       // VCOMH deselect level
    0xA4,             // Output follows RAM content
    0xA6,             // Normal display (not inverted)
    0xAF              // Display ON
  };
  for (size_t i = 0; i < sizeof(init_cmds); i++) {
    oledWriteCmd(init_cmds[i]);
  }
}

// Converts row-major 128x64 bitmap (frame_buf) on the fly to SSD1306/SH1106 vertical pages
static void oledBlitFrame() {
  const uint8_t col_offset = OLED_IS_SH1106 ? 2 : 0;
  for (uint8_t page = 0; page < 8; page++) {
    oledWriteCmd(0xB0 | page);
    oledWriteCmd(0x00 | (col_offset & 0x0F));
    oledWriteCmd(0x10 | ((col_offset >> 4) & 0x0F));

    const uint16_t y_base = (uint16_t)page * 8;
    // Send 128 columns in 8 bursts of 16 bytes (fits safely inside any Wire TX buffer)
    for (uint8_t col_byte = 0; col_byte < 16; col_byte += 2) {
      Wire.beginTransmission(oled_i2c_addr);
      Wire.write(0x40); // Data stream control byte

      for (uint8_t cb = col_byte; cb < col_byte + 2; cb++) {
        const uint8_t r0 = frame_buf[(y_base + 0) * 16 + cb];
        const uint8_t r1 = frame_buf[(y_base + 1) * 16 + cb];
        const uint8_t r2 = frame_buf[(y_base + 2) * 16 + cb];
        const uint8_t r3 = frame_buf[(y_base + 3) * 16 + cb];
        const uint8_t r4 = frame_buf[(y_base + 4) * 16 + cb];
        const uint8_t r5 = frame_buf[(y_base + 5) * 16 + cb];
        const uint8_t r6 = frame_buf[(y_base + 6) * 16 + cb];
        const uint8_t r7 = frame_buf[(y_base + 7) * 16 + cb];

        // Transpose 8x8 bit block from row-major MSB-first to vertical LSB-top page bytes
        for (int8_t b = 7; b >= 0; b--) {
          uint8_t v = ((r0 >> b) & 1)
                    | (((r1 >> b) & 1) << 1)
                    | (((r2 >> b) & 1) << 2)
                    | (((r3 >> b) & 1) << 3)
                    | (((r4 >> b) & 1) << 4)
                    | (((r5 >> b) & 1) << 5)
                    | (((r6 >> b) & 1) << 6)
                    | (((r7 >> b) & 1) << 7);
          Wire.write(v);
        }
      }
      Wire.endTransmission();
    }
  }
}
#endif

// ----------------- IN-PLACE XOR-DELTA SKIP + REPEAT RLE DECODER -------------
static void decodeNextFrame(uint16_t frame_idx) {
  if (frame_idx == 0) {
    memset(frame_buf, 0, sizeof(frame_buf));
  }

  uint32_t idx = pgm_read_dword(&VIDEO_FRAME_OFFSETS[frame_idx]);
  const uint32_t end_idx = pgm_read_dword(&VIDEO_FRAME_OFFSETS[frame_idx + 1]);
  uint16_t pos = 0;

  while (idx < end_idx && pos < 1024) {
    uint8_t op = pgm_read_byte(&VIDEO_STREAM[idx++]);
    if (op < 0x80) {
      // 0x00..0x7F: Skip (op + 1) unchanged bytes
      pos += (uint16_t)(op + 1);
    } else if (op < 0xC0) {
      // 0x80..0xBF: Literal run of (op - 0x80 + 1) XOR delta bytes
      uint8_t cnt = (op - 0x80) + 1;
      while (cnt-- && pos < 1024) {
        frame_buf[pos++] ^= pgm_read_byte(&VIDEO_STREAM[idx++]);
      }
    } else {
      // 0xC0..0xFF: Repeat 1 XOR delta byte (op - 0xC0 + 2) times
      uint8_t cnt = (op - 0xC0) + 2;
      uint8_t val = pgm_read_byte(&VIDEO_STREAM[idx++]);
      while (cnt-- && pos < 1024) {
        frame_buf[pos++] ^= val;
      }
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(50);

  // Auto-detect OLED across common ESP32-C3 Super Mini pin pairs:
  // (8,9), (4,5), (6,7), (5,6), and reversed (9,8)/(5,4) in case SDA/SCL were swapped
  const int pin_pairs[][2] = {
    {8, 9}, {4, 5}, {6, 7}, {5, 6}, {9, 8}, {5, 4}
  };
  bool found = false;
  for (size_t i = 0; i < sizeof(pin_pairs) / sizeof(pin_pairs[0]); i++) {
    if (probeOledPins(pin_pairs[i][0], pin_pairs[i][1])) {
      found = true;
      break;
    }
  }
  if (!found) {
    Wire.end();
    Wire.begin(OLED_DEFAULT_SDA, OLED_DEFAULT_SCL);
    Wire.setClock(OLED_I2C_CLOCK);
  }

#if USE_ADAFRUIT_LIB
  if (!display.begin(SSD1306_SWITCHCAPVCC, oled_i2c_addr)) {
    Serial.println(F("SSD1306 allocation failed"));
    for (;;);
  }
  display.clearDisplay();
  display.display();
#else
  oledInit();
  memset(frame_buf, 0, sizeof(frame_buf));
  oledBlitFrame();
#endif

  Serial.println(F("ESP32-C3 Super Mini 0.96\" OLED Video Player Started"));
  Serial.printf("Total Frames: %d @ %d FPS (Exact Timeline: %.3fs)\n",
                VIDEO_TOTAL_FRAMES, VIDEO_FPS, (float)VIDEO_TOTAL_FRAMES / VIDEO_FPS);

  playback_start_us = micros();
  current_frame_idx = 0;
}

void loop() {
  uint32_t now_us = micros();
  uint32_t elapsed_us = now_us - playback_start_us;

  // Exact 24.000 FPS timeline calculation: target_frame = floor(elapsed_us * 24 / 1,000,000)
  uint32_t target_frame = (uint32_t)(((uint64_t)elapsed_us * VIDEO_FPS) / 1000000ULL);

  if (target_frame >= VIDEO_TOTAL_FRAMES) {
    // Completed exact 42.167s timeline! Loop seamlessly from Frame 0
    playback_start_us = micros();
    current_frame_idx = 0;
    target_frame = 0;
  }

  // If behind wall-clock time, advance delta state sequentially to stay bit-exact
  if (target_frame >= current_frame_idx) {
    while (current_frame_idx <= target_frame && current_frame_idx < VIDEO_TOTAL_FRAMES) {
      decodeNextFrame(current_frame_idx);
      current_frame_idx++;
    }

#if USE_ADAFRUIT_LIB
    display.clearDisplay();
    display.drawBitmap(0, 0, frame_buf, VIDEO_WIDTH, VIDEO_HEIGHT, SSD1306_WHITE);
    display.display();
#else
    oledBlitFrame();
#endif
  } else {
    // Wait until the exact microsecond of the next frame
    uint32_t next_frame_us = (uint32_t)(((uint64_t)current_frame_idx * 1000000ULL) / VIDEO_FPS);
    if (next_frame_us > elapsed_us) {
      uint32_t wait_us = next_frame_us - elapsed_us;
      if (wait_us > 1500) {
        delay((wait_us - 500) / 1000);
      } else {
        delayMicroseconds(wait_us);
      }
    }
  }
}
