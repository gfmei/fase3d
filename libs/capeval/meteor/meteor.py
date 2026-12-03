#!/usr/bin/env python

import os
import subprocess
import threading

# Assumes meteor-1.5.jar is in the same directory as meteor.py.  Change as needed.
METEOR_JAR = 'meteor-1.5.jar'


class Meteor:
    def __init__(self):
        """Start the METEOR Java subprocess (needs ``java`` on PATH, meteor-1.5.jar and data/paraphrase-en.gz next to
        this file; set METEOR_JAVA to use another Java executable)."""
        # the paraphrase table must be the full file, not a Git LFS pointer
        para = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "paraphrase-en.gz")
        if not os.path.isfile(para) or os.path.getsize(para) < 1_000_000:
            raise FileNotFoundError(f"METEOR paraphrase table missing or a Git LFS pointer: {para} (download "
                                    "paraphrase-en.gz, ~62 MB, from coco-caption pycocoevalcap/meteor/data)")
        java_path = os.environ.get("METEOR_JAVA", "java")
        self.meteor_cmd = [java_path, '-jar', '-Xmx2G', METEOR_JAR, '-', '-', '-stdio', '-l', 'en', '-norm']

        # Start the subprocess to run METEOR
        self.meteor_p = subprocess.Popen(self.meteor_cmd, cwd=os.path.dirname(os.path.abspath(__file__)),
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        # Initialize thread locking for safe concurrent usage
        self.lock = threading.Lock()
        # read the JVM's stderr in the background (a full pipe would block it); keep the tail for error messages
        self._stderr_tail = []

        def _drain(pipe, tail):
            for line in iter(pipe.readline, b""):
                tail.append(line.decode(errors="replace").rstrip())
                del tail[:-20]
        threading.Thread(target=_drain, args=(self.meteor_p.stderr, self._stderr_tail), daemon=True).start()

    def compute_score(self, gts, res):
        assert (gts.keys() == res.keys())
        imgIds = gts.keys()
        scores = []

        eval_line = 'EVAL'
        # kill the JVM if it does not answer in time
        timeout = float(os.environ.get("METEOR_TIMEOUT", "600"))
        timer = threading.Timer(timeout, self.meteor_p.kill)
        timer.daemon = True
        timer.start()
        self.lock.acquire()
        try:
            for i in imgIds:
                assert (len(res[i]) >= 1)
                stat = self._stat(res[i][0], gts[i])
                eval_line += ' ||| {}'.format(stat)

            self.meteor_p.stdin.write('{}\n'.format(eval_line).encode())
            self.meteor_p.stdin.flush()
            for i in range(0, len(imgIds)):
                scores.append(float(self.meteor_p.stdout.readline().strip()))
            score = float(self.meteor_p.stdout.readline().strip())
        except Exception as e:
            self.lock.release()
            raise RuntimeError(f"METEOR failed or timed out after {timeout:.0f}s ({e!r}); "
                               f"java stderr tail: {self._stderr_tail[-5:]}") from e
        finally:
            timer.cancel()
        self.lock.release()

        return score, scores

    def method(self):
        return "METEOR"

    def _stat(self, hypothesis_str, reference_list):
        # SCORE ||| reference 1 words ||| reference n words ||| hypothesis words
        hypothesis_str = hypothesis_str.replace('|||', '').replace('  ', ' ')
        score_line = ' ||| '.join(('SCORE', ' ||| '.join(reference_list), hypothesis_str))
        score_line = score_line.replace('\n', '').replace('\r', '')
        self.meteor_p.stdin.write('{}\n'.format(score_line).encode())
        self.meteor_p.stdin.flush()
        return self.meteor_p.stdout.readline().decode().strip()

    def _score(self, hypothesis_str, reference_list):
        self.lock.acquire()
        # SCORE ||| reference 1 words ||| reference n words ||| hypothesis words
        hypothesis_str = hypothesis_str.replace('|||', '').replace('  ', ' ')
        score_line = ' ||| '.join(('SCORE', ' ||| '.join(reference_list), hypothesis_str))
        self.meteor_p.stdin.write('{}\n'.format(score_line))
        stats = self.meteor_p.stdout.readline().strip()
        eval_line = 'EVAL ||| {}'.format(stats)
        # EVAL ||| stats
        self.meteor_p.stdin.write('{}\n'.format(eval_line))
        score = float(self.meteor_p.stdout.readline().strip())
        # the jar returns two values (average and all): read both
        score = float(self.meteor_p.stdout.readline().strip())
        self.lock.release()
        return score

    def __del__(self):
        self.lock.acquire()
        try:
            self.meteor_p.stdin.close()
        except (BrokenPipeError, OSError):      # the JVM has already exited
            pass
        self.meteor_p.kill()
        self.meteor_p.wait()
        self.lock.release()
