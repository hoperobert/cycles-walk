//! Minimalist Architectural HUD Overlay (zero external font dependencies).
//! Renders a razor-clean dark-glass Cycles Viewport Overlay panel into an RGBA8 buffer.

pub struct HudOverlay {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl HudOverlay {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            pixels: vec![0u8; (width * height * 4) as usize],
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
        self.pixels.resize((width * height * 4) as usize, 0);
    }

    pub fn render_lines(&mut self, lines: &[String], crosshair: bool) {
        self.pixels.fill(0);

        let scale = 2i32;
        let char_w = 6 * scale;
        let line_h = 9 * scale;
        let pad_x = 14i32;
        let pad_y = 12i32;

        let max_chars = lines.iter().map(|l| l.len()).max().unwrap_or(0) as i32;
        let box_x0 = 16i32;
        let box_y0 = 16i32;
        let box_w = max_chars * char_w + pad_x * 2;
        let box_h = (lines.len() as i32) * line_h + pad_y * 2 - 4;

        // Translucent dark architectural glass panel with subtle 1px border
        for y in box_y0..(box_y0 + box_h) {
            if y < 0 || y >= self.height as i32 {
                continue;
            }
            for x in box_x0..(box_x0 + box_w) {
                if x < 0 || x >= self.width as i32 {
                    continue;
                }
                let is_border = x == box_x0
                    || x == box_x0 + box_w - 1
                    || y == box_y0
                    || y == box_y0 + box_h - 1;
                let idx = ((y as u32 * self.width + x as u32) * 4) as usize;
                if is_border {
                    self.pixels[idx] = 180;
                    self.pixels[idx + 1] = 185;
                    self.pixels[idx + 2] = 195;
                    self.pixels[idx + 3] = 75;
                } else {
                    self.pixels[idx] = 10;
                    self.pixels[idx + 1] = 11;
                    self.pixels[idx + 2] = 14;
                    self.pixels[idx + 3] = 178;
                }
            }
        }

        for (row, line) in lines.iter().enumerate() {
            let color = if row == 0 {
                [245u8, 248, 255, 250]
            } else if row <= 3 {
                [210u8, 220, 232, 235]
            } else {
                [158u8, 168, 180, 215]
            };
            let ty = box_y0 + pad_y + (row as i32) * line_h;
            for (col, ch) in line.chars().enumerate() {
                let tx = box_x0 + pad_x + (col as i32) * char_w;
                self.draw_char(tx, ty, ch, scale, color);
            }
        }

        // Ultra-subtle center architectural reticle dot when mouse-looking
        if crosshair {
            let cx = (self.width / 2) as i32;
            let cy = (self.height / 2) as i32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx.abs() + dy.abs() <= 1 {
                        self.put_pixel(cx + dx, cy + dy, [240, 245, 255, 130]);
                    }
                }
            }
        }
    }

    fn put_pixel(&mut self, x: i32, y: i32, rgba: [u8; 4]) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let idx = ((y as u32 * self.width + x as u32) * 4) as usize;
        self.pixels[idx..idx + 4].copy_from_slice(&rgba);
    }

    fn draw_char(&mut self, x: i32, y: i32, ch: char, scale: i32, color: [u8; 4]) {
        let g = glyph_5x7(ch.to_ascii_uppercase());
        for (ry, &bits) in g.iter().enumerate() {
            for rx in 0..5 {
                if (bits & (1 << (4 - rx))) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            self.put_pixel(
                                x + rx * scale + sx,
                                y + (ry as i32) * scale + sy,
                                color,
                            );
                        }
                    }
                }
            }
        }
    }
}

fn glyph_5x7(c: char) -> [u8; 7] {
    match c {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        _ => [0x00; 7],
    }
}
