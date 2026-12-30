#!/bin/bash
P=$(cat log/run_post.pid); while kill -0 $P 2>/dev/null; do sleep 5; done; date
