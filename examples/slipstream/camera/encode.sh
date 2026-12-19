#!/usr/bin/env bash
set -euo pipefail
g++ -march=native -ffast-math -O3 -std=c++17 -fopenmp "$(dirname "$0")/print.cpp" -lpng -o print
OMP_NUM_THREADS=12 ./print 11 0 1055 |
    ffmpeg -loglevel warning -stats -nostdin -f rawvideo -pix_fmt rgb24 -s:v 1928x1188 -framerate 60000/1001 -i - \
      -vf 'scale=1920:1080:flags=lanczos+accurate_rnd:out_color_matrix=bt709,setsar=1,format=yuv420p' \
      -c:v libx264 -preset medium -crf 15 -threads 14 -color_trc bt709 -colorspace bt709 -color_primaries bt709 -an picture.mp4
ffmpeg -nostdin -loglevel error -i picture.mp4 -i master.wav -map 0:v -map 1:a -c:v copy -c:a aac -ar 48000 -b:a 256k \
    -movflags +faststart -metadata title=Slipstream -metadata comment="Captain Falcon vs Fox on Big Blue" Slipstream.mp4
