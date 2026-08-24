import express from 'express';
import multer from 'multer';
import sqlite3 from 'sqlite3';
import { open } from 'sqlite';
import { Server } from 'socket.io';
import { createServer } from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import cors from 'cors';
import fs from 'fs';
import sharp from 'sharp';
import { spawn } from 'child_process';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const httpServer = createServer(app);

const io = new Server(httpServer, {
  cors: {
    origin: '*',
  },
});

app.use(cors());
app.use(express.json());


// ============================================================================
// Upload configuration
// ============================================================================

const upload = multer({
  storage: multer.memoryStorage(),

  limits: {
    // Browser voice recordings should be much smaller than this.
    // ESP32 320x320 RGB565 frames are only 204800 bytes.
    fileSize: 2 * 1024 * 1024,
  },
});


// ============================================================================
// Camera configuration
// ============================================================================

const CAMERA_WIDTH = 320;
const CAMERA_HEIGHT = 320;

const CAMERA_RGB565_BYTES =
  CAMERA_WIDTH *
  CAMERA_HEIGHT *
  2;


// ============================================================================
// RGB565 -> RGB888
// ============================================================================

function rgb565ToRgb888(rgb565Buffer) {
  const pixelCount =
    rgb565Buffer.length / 2;

  const rgb888 =
    Buffer.alloc(pixelCount * 3);

  for (let i = 0; i < pixelCount; i++) {

    // Arducam RGB565 is big-endian:
    //
    // byte 0 = high byte
    // byte 1 = low byte

    const highByte =
      rgb565Buffer[i * 2];

    const lowByte =
      rgb565Buffer[i * 2 + 1];

    const rgb565 =
      (highByte << 8) |
      lowByte;

    let r =
      (rgb565 >> 11) & 0x1F;

    let g =
      (rgb565 >> 5) & 0x3F;

    let b =
      rgb565 & 0x1F;

    // Expand RGB565 channels to RGB888.

    r =
      (r << 3) |
      (r >> 2);

    g =
      (g << 2) |
      (g >> 4);

    b =
      (b << 3) |
      (b >> 2);

    rgb888[i * 3 + 0] = r;
    rgb888[i * 3 + 1] = g;
    rgb888[i * 3 + 2] = b;
  }

  return rgb888;
}


// ============================================================================
// RGB565 -> JPEG
// ============================================================================

async function rgb565ToJpeg(
  rgb565Buffer,
  width = CAMERA_WIDTH,
  height = CAMERA_HEIGHT
) {
  const rgb888 =
    rgb565ToRgb888(
      rgb565Buffer
    );

  return sharp(
    rgb888,
    {
      raw: {
        width,
        height,
        channels: 3,
      },
    }
  )
    .jpeg({
      quality: 85,
    })
    .toBuffer();
}


// ============================================================================
// Database
// ============================================================================

let db;


async function initDatabase() {
  const dataDir =
    path.join(
      __dirname,
      'data'
    );

  if (!fs.existsSync(dataDir)) {
    fs.mkdirSync(
      dataDir,
      {
        recursive: true,
      }
    );

    console.log(
      '📁 Created data directory:',
      dataDir
    );
  }

  const dbPath =
    path.join(
      dataDir,
      'camera.db'
    );

  console.log(
    '📂 Database path:',
    dbPath
  );

  db =
    await open({
      filename: dbPath,
      driver: sqlite3.Database,
    });

  await db.exec(`
    CREATE TABLE IF NOT EXISTS detections (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      timestamp INTEGER NOT NULL,
      probability REAL NOT NULL,
      result TEXT NOT NULL,
      image_data BLOB,
      boxes TEXT DEFAULT '[]'
    );

    CREATE INDEX IF NOT EXISTS idx_timestamp
    ON detections(timestamp);

    CREATE INDEX IF NOT EXISTS idx_result
    ON detections(result);
  `);

  // Upgrade existing databases that were created
  // before bounding boxes were added.

  const columns =
    await db.all(
      'PRAGMA table_info(detections)'
    );

  const hasBoxesColumn =
    columns.some(
      column =>
        column.name === 'boxes'
    );

  if (!hasBoxesColumn) {
    console.log(
      '📦 Adding boxes column to existing database...'
    );

    await db.exec(`
      ALTER TABLE detections
      ADD COLUMN boxes TEXT DEFAULT '[]'
    `);

    console.log(
      '✅ boxes column added'
    );
  }

  console.log(
    '✅ Database initialized successfully'
  );
}


// ============================================================================
// ESP32 inference upload
// ============================================================================

app.post(
  '/upload-inference',

  upload.fields([
    {
      name: 'metadata',
    },
    {
      name: 'image',
    },
  ]),

  async (req, res) => {
    const requestStart =
      performance.now();

    try {

      // ----------------------------------------------------------------------
      // Validate multipart data
      // ----------------------------------------------------------------------

      if (
        !req.body ||
        typeof req.body.metadata !== 'string'
      ) {
        throw new Error(
          'Missing metadata field'
        );
      }

      if (
        !req.files ||
        !req.files.image ||
        !req.files.image[0]
      ) {
        throw new Error(
          'Missing image field'
        );
      }

      const metadata =
        JSON.parse(
          req.body.metadata
        );

      const rawImageBuffer =
        req.files.image[0].buffer;

      // ----------------------------------------------------------------------
      // Validate RGB565 frame
      // ----------------------------------------------------------------------

      if (
        rawImageBuffer.length !==
        CAMERA_RGB565_BYTES
      ) {
        throw new Error(
          `Unexpected image size: ` +
          `${rawImageBuffer.length} bytes; ` +
          `expected ${CAMERA_RGB565_BYTES} bytes ` +
          `for ${CAMERA_WIDTH}x${CAMERA_HEIGHT} RGB565`
        );
      }

      // ----------------------------------------------------------------------
      // JPEG conversion stays on laptop/backend
      // ----------------------------------------------------------------------

      const conversionStart =
        performance.now();

      const jpegBuffer =
        await rgb565ToJpeg(
          rawImageBuffer,
          CAMERA_WIDTH,
          CAMERA_HEIGHT
        );

      const conversionMs =
        performance.now() -
        conversionStart;

      // ----------------------------------------------------------------------
      // Inference result
      // ----------------------------------------------------------------------

      const boxes =
        Array.isArray(
          metadata.boxes
        )
          ? metadata.boxes
          : [];

      console.log(
        `🐕 Inference: ` +
        `result=${metadata.result}, ` +
        `probability=${metadata.probability}, ` +
        `boxes=${boxes.length}, ` +
        `raw=${rawImageBuffer.length} B, ` +
        `jpeg=${jpegBuffer.length} B, ` +
        `jpegTime=${conversionMs.toFixed(1)} ms`
      );

      // ----------------------------------------------------------------------
      // Store image + inference metadata together
      // ----------------------------------------------------------------------

      const dbStart =
        performance.now();

      const result =
        await db.run(
          `
          INSERT INTO detections (
            timestamp,
            probability,
            result,
            image_data,
            boxes
          )
          VALUES (?, ?, ?, ?, ?)
          `,

          metadata.timestamp,
          metadata.probability,
          metadata.result,
          jpegBuffer,
          JSON.stringify(
            boxes
          )
        );

      const dbMs =
        performance.now() -
        dbStart;

      // ----------------------------------------------------------------------
      // Send EXACT matching JPEG + boxes to frontend
      // ----------------------------------------------------------------------
      //
      // Previously the frontend received the inference event and then made
      // another request to /api/image/:id. That added unnecessary latency.
      //
      // The JPEG already exists here, so send it immediately together with
      // the inference metadata.

      const base64Image =
        `data:image/jpeg;base64,${jpegBuffer.toString('base64')}`;

      io.emit(
        'new-detection',
        {
          id:
            result.lastID,

          timestamp:
            metadata.timestamp,

          probability:
            metadata.probability,

          result:
            metadata.result,

          boxes,

          image:
            base64Image,
        }
      );

      const totalMs =
        performance.now() -
        requestStart;

      console.log(
        `📷 Backend frame timing: ` +
        `jpeg=${conversionMs.toFixed(1)} ms ` +
        `db=${dbMs.toFixed(1)} ms ` +
        `total=${totalMs.toFixed(1)} ms`
      );

      return res.json({
        success: true,
        id: result.lastID,
        type: 'inference',
      });

    }
    catch (error) {
      console.error(
        '❌ Error processing upload:',
        error
      );

      return res
        .status(500)
        .json({
          error:
            error.message,
        });
    }
  }
);


// ============================================================================
// Detection history API
// ============================================================================

app.get(
  '/api/detections',

  async (req, res) => {
    try {
      const limit =
        Math.min(
          parseInt(
            req.query.limit
          ) || 200,
          500
        );

      const rows =
        await db.all(
          `
          SELECT
            id,
            timestamp,
            probability,
            result,
            boxes
          FROM detections
          ORDER BY timestamp DESC
          LIMIT ?
          `,
          limit
        );

      const detections =
        rows.map(
          row => {
            let boxes = [];

            try {
              boxes =
                JSON.parse(
                  row.boxes ||
                  '[]'
                );
            }
            catch {
              boxes = [];
            }

            return {
              id:
                row.id,

              timestamp:
                row.timestamp,

              probability:
                row.probability,

              result:
                row.result,

              boxes,
            };
          }
        );

      res.set(
        'Cache-Control',
        'no-store'
      );

      return res.json(
        detections
      );

    }
    catch (error) {
      console.error(
        'Error fetching detections:',
        error
      );

      return res
        .status(500)
        .json({
          error:
            error.message,
        });
    }
  }
);
// ============================================================================
// Random detection sample API
// ============================================================================

app.get(
  '/api/detections/random',

  async (req, res) => {
    try {
      const requested =
        parseInt(
          req.query.limit,
          10
        );

      const limit =
        Number.isFinite(requested) &&
        requested > 0
          ? Math.min(requested, 1000)
          : 200;

      const rows =
        await db.all(
          `
          SELECT
            id,
            timestamp,
            probability,
            result,
            boxes
          FROM detections
          WHERE image_data IS NOT NULL
          ORDER BY RANDOM()
          LIMIT ?
          `,
          limit
        );

      const detections =
        rows.map(
          row => {
            let boxes = [];

            try {
              boxes =
                JSON.parse(
                  row.boxes || '[]'
                );
            }
            catch {
              boxes = [];
            }

            return {
              id:
                row.id,

              timestamp:
                row.timestamp,

              probability:
                row.probability,

              result:
                row.result,

              boxes,
            };
          }
        );

      res.set(
        'Cache-Control',
        'no-store'
      );

      return res.json(
        detections
      );
    }
    catch (error) {
      console.error(
        'Error fetching random detections:',
        error
      );

      return res
        .status(500)
        .json({
          error:
            error.message,
        });
    }
  }
);

// ============================================================================
// Detection image API
// ============================================================================
//
// This remains useful for:
// - initial page load
// - history
// - fallback if a live Socket.IO image isn't present
//
// Normal live updates no longer need this extra request.

app.get(
  '/api/image/:id',

  async (req, res) => {
    try {
      const result =
        await db.get(
          `
          SELECT image_data
          FROM detections
          WHERE id = ?
          `,
          req.params.id
        );

      if (
        result &&
        result.image_data
      ) {
        res.set(
          'Content-Type',
          'image/jpeg'
        );

        res.set(
          'Cache-Control',
          'no-store'
        );

        return res.send(
          result.image_data
        );
      }

      return res
        .status(404)
        .json({
          error:
            'Image not found',
        });

    }
    catch (error) {
      console.error(
        'Error fetching image:',
        error
      );

      return res
        .status(500)
        .json({
          error:
            error.message,
        });
    }
  }
);


// ============================================================================
// Statistics
// ============================================================================

app.get(
  '/api/statistics',

  async (req, res) => {
    try {
      const hours =
        parseInt(
          req.query.hours
        ) || 24;

      const since =
        Date.now() -
        (
          hours *
          3600000
        );

      const stats =
        await db.get(
          `
          SELECT
            COUNT(*) AS total_detections,

            SUM(
              CASE
                WHEN result = 'NOT_ALLOWED'
                THEN 1
                ELSE 0
              END
            ) AS not_allowed_count,

            AVG(probability)
              AS avg_probability,

            MIN(probability)
              AS min_probability,

            MAX(probability)
              AS max_probability

          FROM detections

          WHERE timestamp > ?
          `,
          since
        );

      const hourly =
        await db.all(
          `
          SELECT

            strftime(
              '%H',
              datetime(
                timestamp / 1000,
                'unixepoch'
              )
            ) AS utc_hour,

            MIN(timestamp)
              AS sample_ts,

            COUNT(*)
              AS count,

            SUM(
              CASE
                WHEN result = 'NOT_ALLOWED'
                THEN 1
                ELSE 0
              END
            ) AS violations

          FROM detections

          WHERE timestamp > ?

          GROUP BY utc_hour

          ORDER BY utc_hour
          `,
          since
        );

      const localHourly =
        hourly.map(
          row => {
            const date =
              new Date(
                row.sample_ts
              );

            const localHour =
              date
                .toLocaleTimeString(
                  'en-GB',
                  {
                    hour:
                      '2-digit',

                    minute:
                      '2-digit',

                    timeZone:
                      'Europe/Brussels',
                  }
                )
                .slice(
                  0,
                  5
                );

            return {
              hour:
                localHour,

              count:
                row.count,

              violations:
                row.violations,
            };
          }
        );

      res.set(
        'Cache-Control',
        'no-store'
      );

      return res.json({
        stats,
        hourly:
          localHourly,
      });

    }
    catch (error) {
      console.error(
        'Error fetching statistics:',
        error
      );

      return res
        .status(500)
        .json({
          error:
            error.message,
        });
    }
  }
);


// ============================================================================
// Health
// ============================================================================

app.get(
  '/health',

  (req, res) => {
    res.json({
      status:
        'ok',

      timestamp:
        Date.now(),

      database:
        db
          ? 'connected'
          : 'disconnected',
    });
  }
);


// ============================================================================
// Socket.IO
// ============================================================================

io.on(
  'connection',

  socket => {
    console.log(
      '🌐 Web client connected:',
      socket.id
    );

    socket.on(
      'disconnect',

      () => {
        console.log(
          '🌐 Web client disconnected:',
          socket.id
        );
      }
    );
  }
);


// ============================================================================
// Voice messages
// Browser -> backend -> ffmpeg -> PCM16 -> ESP32
// ============================================================================

const AUDIO_SAMPLE_RATE = 16000;
const AUDIO_CHANNELS = 1;
const AUDIO_BITS_PER_SAMPLE = 16;
const AUDIO_MAX_SECONDS = 3;

const AUDIO_MAX_PCM_BYTES =
  AUDIO_SAMPLE_RATE *
  AUDIO_CHANNELS *
  (
    AUDIO_BITS_PER_SAMPLE /
    8
  ) *
  AUDIO_MAX_SECONDS;


let latestAudioMessage = null;
let nextAudioMessageId = 1;
let audioPending = false;


// ============================================================================
// Convert browser recording to PCM16 mono 16 kHz
// ============================================================================

function convertAudioToPcm16(
  inputBuffer
) {
  return new Promise(
    (
      resolve,
      reject
    ) => {

      const ffmpeg =
        spawn(
          'ffmpeg',

          [
            '-hide_banner',

            '-loglevel',
            'error',

            // Automatically detect WebM/Opus,
            // MP4/AAC, etc.
            '-i',
            'pipe:0',

            // Server-side maximum duration.
            '-t',
            String(
              AUDIO_MAX_SECONDS
            ),

            '-vn',

            '-ac',
            String(
              AUDIO_CHANNELS
            ),

            '-ar',
            String(
              AUDIO_SAMPLE_RATE
            ),

            '-acodec',
            'pcm_s16le',

            '-f',
            's16le',

            'pipe:1',
          ],

          {
            stdio: [
              'pipe',
              'pipe',
              'pipe',
            ],
          }
        );


      const stdoutChunks = [];
      const stderrChunks = [];


      ffmpeg.stdout.on(
        'data',

        chunk => {
          stdoutChunks.push(
            chunk
          );
        }
      );


      ffmpeg.stderr.on(
        'data',

        chunk => {
          stderrChunks.push(
            chunk
          );
        }
      );


      ffmpeg.on(
        'error',

        error => {
          reject(
            new Error(
              `Unable to start ffmpeg: ` +
              `${error.message}`
            )
          );
        }
      );


      ffmpeg.on(
        'close',

        code => {
          if (code !== 0) {
            reject(
              new Error(
                `ffmpeg exited with code ${code}: ` +
                Buffer
                  .concat(
                    stderrChunks
                  )
                  .toString()
              )
            );

            return;
          }


          const pcm =
            Buffer.concat(
              stdoutChunks
            );


          if (
            pcm.length ===
            0
          ) {
            reject(
              new Error(
                'ffmpeg produced an empty PCM stream'
              )
            );

            return;
          }


          if (
            pcm.length >
            AUDIO_MAX_PCM_BYTES
          ) {
            reject(
              new Error(
                `PCM output is too large: ` +
                `${pcm.length} bytes`
              )
            );

            return;
          }


          resolve(
            pcm
          );
        }
      );


      ffmpeg.stdin.on(
        'error',

        error => {

          // If ffmpeg already terminated because
          // the input was invalid, stdin may receive
          // EPIPE. The close callback gives the
          // useful ffmpeg error instead.

          if (
            error.code !==
            'EPIPE'
          ) {
            reject(
              error
            );
          }
        }
      );


      ffmpeg.stdin.end(
        inputBuffer
      );
    }
  );
}


// ============================================================================
// Upload voice recording from frontend
// ============================================================================

app.post(
  '/api/audio-message',

  upload.single(
    'audio'
  ),

  async (req, res) => {
    try {

      if (
        !req.file ||
        !req.file.buffer ||
        req.file.buffer.length === 0
      ) {
        return res
          .status(400)
          .json({
            error:
              'No audio recording received',
          });
      }


      const conversionStart =
        performance.now();


      const pcm =
        await convertAudioToPcm16(
          req.file.buffer
        );


      const conversionMs =
        performance.now() -
        conversionStart;


      const id =
        nextAudioMessageId++;


      latestAudioMessage = {
        id,

        pcm,

        createdAt:
          Date.now(),
      };


      audioPending =
        true;


      console.log(
        `🎙 Voice message ${id}: ` +
        `${req.file.buffer.length} uploaded bytes -> ` +
        `${pcm.length} PCM bytes ` +
        `(${conversionMs.toFixed(1)} ms)`
      );


      io.emit(
        'audio-message-ready',

        {
          id,

          bytes:
            pcm.length,

          createdAt:
            latestAudioMessage.createdAt,
        }
      );


      return res.json({
        success:
          true,

        id,

        bytes:
          pcm.length,

        sampleRate:
          AUDIO_SAMPLE_RATE,

        channels:
          AUDIO_CHANNELS,

        bitsPerSample:
          AUDIO_BITS_PER_SAMPLE,
      });

    }
    catch (error) {
      console.error(
        '❌ Audio message conversion failed:',
        error
      );


      return res
        .status(500)
        .json({
          error:
            error.message,
        });
    }
  }
);


// ============================================================================
// ESP32 checks whether a recording is waiting
// ============================================================================

app.get(
  '/api/check-audio',

  (req, res) => {
    res.set(
      'Cache-Control',
      'no-store'
    );


    if (
      !audioPending ||
      !latestAudioMessage
    ) {
      return res.json({
        available:
          false,
      });
    }


    return res.json({
      available:
        true,

      id:
        latestAudioMessage.id,

      bytes:
        latestAudioMessage.pcm.length,

      createdAt:
        latestAudioMessage.createdAt,
    });
  }
);


// ============================================================================
// ESP32 downloads PCM recording
// ============================================================================

app.get(
  '/api/audio-message/:id',

  (req, res) => {
    const id =
      Number(
        req.params.id
      );


    if (
      !latestAudioMessage ||
      latestAudioMessage.id !==
        id
    ) {
      return res
        .status(404)
        .json({
          error:
            'Audio message not found',
        });
    }


    const pcm =
      latestAudioMessage.pcm;


    // Consider it consumed once the ESP32
    // starts fetching the recording.

    audioPending =
      false;


    res.set({
      'Content-Type':
        'application/octet-stream',

      'Content-Length':
        String(
          pcm.length
        ),

      'Cache-Control':
        'no-store',

      'X-Audio-Sample-Rate':
        String(
          AUDIO_SAMPLE_RATE
        ),

      'X-Audio-Channels':
        String(
          AUDIO_CHANNELS
        ),

      'X-Audio-Bits':
        String(
          AUDIO_BITS_PER_SAMPLE
        ),
    });


    return res.send(
      pcm
    );
  }
);


// ============================================================================
// Sleep mode
// ============================================================================

let sleepModeEnabled =
  true;


app.get(
  '/api/sleep-mode',

  (req, res) => {
    res.set(
      'Cache-Control',
      'no-store'
    );

    res.json({
      enabled:
        sleepModeEnabled,
    });
  }
);


app.post(
  '/api/sleep-mode',

  (req, res) => {

    sleepModeEnabled =
      Boolean(
        req.body.enabled
      );


    console.log(
      `💤 Sleep mode: ` +
      `${sleepModeEnabled ? 'ON' : 'OFF'}`
    );


    res.json({
      enabled:
        sleepModeEnabled,
    });
  }
);


// ============================================================================
// Start server
// ============================================================================

const PORT = 8080;


initDatabase()
  .then(
    () => {
      httpServer.listen(
        PORT,

        '0.0.0.0',

        () => {
          console.log(
            `\nDogCam backend running on port ${PORT}`
          );

          console.log(
            `   Inference upload: ` +
            `http://localhost:${PORT}/upload-inference`
          );

          console.log(
            `   Detections: ` +
            `http://localhost:${PORT}/api/detections`
          );

          console.log(
            `   Images: ` +
            `http://localhost:${PORT}/api/image/:id`
          );

          console.log(
            `   Statistics: ` +
            `http://localhost:${PORT}/api/statistics`
          );

          console.log(
            `   Health: ` +
            `http://localhost:${PORT}/health`
          );

          console.log(
            `   Voice upload: ` +
            `http://localhost:${PORT}/api/audio-message`
          );

          console.log(
            `   Voice poll: ` +
            `http://localhost:${PORT}/api/check-audio`
          );

          console.log(
            `   Sleep mode: ` +
            `http://localhost:${PORT}/api/sleep-mode`
          );

          console.log(
            '\nWaiting for ESP32 connection...\n'
          );
        }
      );
    }
  )
  .catch(
    error => {
      console.error(
        '❌ Failed to initialize database:',
        error
      );

      process.exit(1);
    }
  );
