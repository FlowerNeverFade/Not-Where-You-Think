"""RynnVLA-002 on LIBERO (runs in the RynnVLA-002 environment; https://github.com/alibaba-damo-academy/RynnVLA-002).

The checkpoints are the authors' VLA_model_256/<suite> models with the continuous action head.  The worker follows the
repository's LIBERO evaluation: rynnvla-002/evals_libero/
eval_<suite>_his_2_third_view_wrist_w_state_<T>_256_abiw_continous.sh starts
rynnvla-002/eval_solver_libero_continous_w_state.py, which queries the model through
libero_util/Chameleon_utils.get_action_Chameleon_dis_awm_ck_continous_action and model.generate_action_head.  The
chunk length T is 10 on libero_10 and libero_spatial and 5 on libero_object and libero_goal, and the evaluation
executes all T actions.  Action and state normalization are the same for every suite.

  images   The official evaluation renders 256 px images and rotates them by 180 degrees, without resizing: these are
           the protocol's agent and wrist images, used as they are.  The repository's ItemProcessor leaves a 256 px
           image unchanged and encodes it with the Chameleon VQ tokenizer into 16 x 16 codes; with the start, size,
           line-break and end tokens an image takes 276 tokens.
  history  The prompt holds the two views of the previous environment step and of the current one:
           [agent(t-1), wrist(t-1), agent(t), wrist(t)].  The first query of an episode has no earlier frame and
           holds [agent(t), wrist(t)] only, in the official evaluation as in the training data.  The protocol marks
           that query with item["first_query"] (and repeats the first frame in the history).  Without the flag, a
           history frame that equals the current frame, images and state, counts as "no earlier frame".
  state    The 8-D state of the current frame only (item["state8"]).  The ItemProcessor scales it to [-1, 1] with the
           fixed minima and maxima of data/item_processor.py, clips it and maps it to 256 bins: 10 state tokens.
  prompt   "What action should the robot take to {language}?<|state|>", one "<|image|>" per image and the separator
           "<reserved08706>", with the begin-of-sequence token in front and the action-start token 10004
           (<reserved10000>) at the end.
  model    One causal forward pass of the 7B Chameleon language model in bfloat16.  The final hidden states of the
           tokens before the action-start token go to the action head, a 2-layer transformer encoder over them and
           T x 7 learned queries followed by an MLP, which returns T x 7 actions in [-1, 1].  Nothing is sampled and
           the generated token is not used: the seed has no effect.
  actions  Un-normalized with the minima and maxima of the evaluation script.  The gripper dimension has minimum -1
           and maximum 1, so the head's value passes through: near -1 (open) or +1 (close), for example -1.0078, not
           binarized, not clipped, sign unchanged.
  extras   Per item {"first_query": bool, "n_images": 2 or 4, "n_tokens": length of the prompt}.

Batching (--batch-mode):
  fast      (default) Fixed shapes, so that an item's actions do not depend on the other items of the call.
            (1) Every distinct image of the call (equal images are encoded once) passes through the VQ encoder in
            batches of exactly --vq-chunk images, the last batch padded by repeating its last image.  Arithmetic and
            memory layout are those of the official per-image call.  (2) Prompts are grouped by length (four images,
            two images, other instructions), and every group runs the language model and the action head in batches
            of exactly --fast-batch prompts, the last batch padded by repeating its last prompt; padded rows are
            dropped.
            An item therefore always meets the same kernel shapes, and its actions are bitwise the same alone, at any
            position and with any neighbours: 0 violations in 160 comparisons (27 items in calls of 1 to 12 items,
            also across processes).  Against the official single-item numerics the batched matrix products and
            convolutions round differently, and a VQ code can flip on a near tie: on 8 queries captured from the
            official evaluation of libero_10 the actions differ by at most 0.0037 on the arm dimensions and 0.0078
            on the gripper dimension, one bfloat16 step of a head output near 1 (0.00055 on average), and 11 of the
            13248 image tokens of 48 images differ from the per-image encoding.
            A call of 8 items takes 1.4 to 2.3 s on one GPU, and a call of one item costs a whole fixed batch
            (0.84 s): send 8 items, or a multiple of 8, per call.  Peak GPU memory: 15.5 GiB allocated by torch,
            17.6 GiB for the process.
  official  One item at a time through the authors' own code: the ItemProcessor tokenizes image by image, and
            model.generate_action_head runs the model, including the language-model head that the action head does
            not read.

options:  --repo DIR           RynnVLA-002 checkout (required).  Its modules are plain folders, so the worker puts
                               DIR/rynnvla-002 and DIR at the front of sys.path.  The repository's ItemProcessor opens
                               the Chameleon image tokenizer through fixed relative paths, so the folder
                               DIR/rynnvla-002/ckpts/chameleon/tokenizer has to hold text_tokenizer.json, vqgan.yaml
                               and vqgan.ckpt (chameleon/tokenizer of Alibaba-DAMO-Academy/WorldVLA), as the
                               repository's README describes
          --checkpoint DIR     the downloaded folder VLA_model_256/<suite> of Alibaba-DAMO-Academy/RynnVLA-002
          --tokenizer DIR      a download of Alpha-VLLM/Lumina-mGPT-7B-768 without the weights (tokenizer.json,
                               tokenizer_config.json, special_tokens_map.json, config.json, generation_config.json);
                               only the text tokenizer is read.  The repository's scripts name revision
                               9624463a82ea5ce814af9b561dcd08a31082c3af
          --batch-mode MODE    fast or official, see above
          --fast-batch N       fast mode: prompts per language-model batch (default 8)
          --vq-chunk N         fast mode: images per VQ-encoder batch (default 16)
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys

import numpy as np

from . import base

# eval_solver_libero_continous_w_state.py: Solver.unnorm_action_min_max (same values as the training-time
# norm_action of data/item_processor.FlexARItemProcessor_Action_State)
ACT_MIN = np.array([-0.9375, -0.9375, -0.9375, -0.24214286, -0.375, -0.36428571, -1.0])
ACT_MAX = np.array([0.9375, 0.9375, 0.9375, 0.34821429, 0.375, 0.375, 1.0])
ACTION_START_TOKEN = 10004  # <reserved10000>; Chameleon_utils appends it to the prompt tokens
STATE_KEYS = ("eef_pos", "eef_quat", "gripper_qpos", "state8")
# official chunk (time_horizon) per suite, from the names of the evals_libero/*_continous.sh scripts
SUITE_HORIZON = {"libero_10": 10, "libero_spatial": 10, "libero_object": 5, "libero_goal": 5}
# fixed by the evaluation scripts and the checkpoints
ACTION_DIM = 7  # --action_dim
MAX_SEQ_LEN = 8192  # --max_seq_len (enters the model configuration only)
RESOLUTION = 256  # image size of the VLA_model_256 checkpoints; the evaluation renders at this size
DEVICE = "cuda:0"  # the card that the caller selects with CUDA_VISIBLE_DEVICES


def parse_args(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--exec-steps", type=int, default=0, help="0: official, the whole chunk")
    p.add_argument("--batch-mode", choices=["fast", "official"], default="fast")
    p.add_argument("--fast-batch", type=int, default=8, help="fast mode: fixed LLM/head batch (padded)")
    p.add_argument("--vq-chunk", type=int, default=16, help="fast mode: fixed VQ-encoder batch in images (padded)")
    a = p.parse_args(argv)
    if a.suite not in SUITE_HORIZON:
        raise ValueError("unknown suite %s" % a.suite)
    # absolute paths: the worker changes the working directory while it builds the ItemProcessor
    a.repo, a.checkpoint, a.tokenizer = (os.path.abspath(x) for x in (a.repo, a.checkpoint, a.tokenizer))
    a.time_horizon = SUITE_HORIZON[a.suite]
    a.exec_steps = a.exec_steps or a.time_horizon
    return a


def _same_frame(h, it):
    """True when history frame h is a copy of the current frame (the protocol's convention at the episode start)."""
    for k in ("agent", "wrist"):
        if not np.array_equal(np.asarray(h[k]), np.asarray(it[k])):
            return False
    for k in STATE_KEYS:
        if k in h and k in it and not np.array_equal(np.asarray(h[k]), np.asarray(it[k])):
            return False
    return True


class RynnVLA(base.Policy):
    def __init__(self, argv):
        args = parse_args(argv)
        self.args = args
        code = os.path.join(args.repo, "rynnvla-002")
        for pth in (args.repo, code):  # code first: packages `model`, `data`, `libero_util`; repo: `xllmx`
            if pth in sys.path:
                sys.path.remove(pth)
            sys.path.insert(0, pth)
        import torch
        from PIL import Image
        from transformers import GenerationConfig
        from model import ChameleonXLLMXForConditionalGeneration_ck_action_head
        from data.pre_tokenize_action_state import ItemProcessor

        self.torch, self.Image = torch, Image
        self.device = torch.device(DEVICE)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        # == Solver._model_func of the official evaluation (kwargs of the evaluation script)
        model = ChameleonXLLMXForConditionalGeneration_ck_action_head.from_pretrained(
            args.checkpoint,
            action_dim=ACTION_DIM,
            time_horizon=args.time_horizon,
            max_position_embeddings=MAX_SEQ_LEN,
            mask_image_logits=False,  # --unmask_image_logits
            dropout=0.05,
            z_loss_weight=1e-5,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
        )
        self.model = model.to(self.device)
        self.model.eval()
        self.attn_impl = getattr(self.model.config, "_attn_implementation", "?")
        # the ItemProcessor opens ../ckpts/chameleon/tokenizer/* relative to the cwd (the evaluation runs in
        # evals_libero/)
        cwd = os.getcwd()
        os.chdir(os.path.join(code, "evals_libero"))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.proc = ItemProcessor(target_size=RESOLUTION, tokenizer=args.tokenizer)
        finally:
            os.chdir(cwd)
        # == Chameleon_utils.get_action_Chameleon_dis_awm_ck_continous_action (used only by --batch-mode official)
        self.gen_cfg = GenerationConfig(max_new_tokens=1, max_length=self.model.config.max_position_embeddings,
                                        temperature=1, top_k=None, do_sample=False, eos_token_id=[8710])
        self.T, self.A = args.time_horizon, ACTION_DIM
        # fast mode: the pieces of FlexARItemProcessor_Action_State.process_image / process_item, vectorized
        import model.chameleon_vae_ori.vqgan as vqgan_mod
        P = self.proc
        self._nonlinearity = vqgan_mod.nonlinearity
        self.vq = P.chameleon_ori_image_tokenizer._vq_model
        self.vq_dtype = self.vq.encoder.conv_in.weight.dtype
        self.img2bpe = P.chameleon_ori_translation.img2bpe_mapping_tensor
        self.tok_image = P.d_media_symbol2token["<|image|>"]
        self.tok_state = P.d_media_symbol2token["<|state|>"]
        g = RESOLUTION // P.patch_size  # 256 / 32 = 8 grids each way -> 16 x 16 VQ codes
        crop = [c for c in P.crop_size_list if c == (RESOLUTION, RESOLUTION)]
        assert crop, "square crop size missing"  # var_center_crop is the identity for resolution x resolution input
        self.img_head = [P.token2id(P.image_start_token), P.token2id(P.get_n_grids_token(g)),
                         P.token2id(P.get_n_grids_token(g))]
        self.img_tail = [P.token2id(P.image_end_token)]
        self.newline = P.token2id(P.new_line_token)
        self.lat = RESOLUTION // 16
        self._templates = {}

    # ------------------------------------------------------------------ protocol
    def info(self):
        a = self.args
        if a.batch_mode == "fast":
            mode = "fixed batches of %d prompts and %d images" % (a.fast_batch, a.vq_chunk)
        else:
            mode = "one item at a time through the official call"
        return {
            "name": "rynnvla002_vla256_%s_continuous" % a.suite,
            "chunk": a.time_horizon,
            "exec_steps": a.exec_steps,
            "n_history": 1,
            "history_stride": 1,
            "stochastic": False,
            "notes": ("official LIBERO evaluation prompt (state and both views of steps t-1 and t; two images at the "
                      "first query); regression head (no noise); %s; attention %s" % (mode, self.attn_impl)),
        }

    def infer(self, items):
        if self.args.batch_mode == "fast":
            return self.fast_infer(items)
        B = len(items)
        out = np.zeros((B, self.T, self.A), dtype=np.float32)
        extras = []
        toks = []
        for it in items:
            tk, first, n_img = self.item_tokens(it)
            toks.append(tk)
            extras.append({"first_query": bool(first), "n_images": n_img, "n_tokens": len(tk)})
        for i, tk in enumerate(toks):
            out[i] = self.unnorm(self.official_one(tk))
        return {"actions": out, "extras": extras}

    # ------------------------------------------------------------------ pieces
    def pil(self, arr):
        a = np.asarray(arr)
        if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
            raise ValueError("image must be uint8 HxWx3, got %s %s" % (a.dtype, a.shape))
        if a.shape[:2] != (RESOLUTION, RESOLUTION):
            raise ValueError("the official evaluation renders %dx%d, got %s" % (RESOLUTION, RESOLUTION, a.shape))
        return self.Image.fromarray(np.ascontiguousarray(a))

    def item_inputs(self, it):
        """Official model inputs for one item: (PIL images in prompt order, float64 state8, first_query)."""
        hist = it.get("history") or []
        first = self.is_first(it)
        imgs = []
        if not first:
            h = hist[-1]  # frame of env step t-1
            imgs += [self.pil(h["agent"]), self.pil(h["wrist"])]
        imgs += [self.pil(it["agent"]), self.pil(it["wrist"])]
        state = np.asarray(it["state8"], dtype=np.float64).reshape(8).copy()
        return imgs, state, bool(first)

    def item_tokens(self, it):
        """Prompt tokens exactly as the official evaluation builds them; returns (tokens, first_query, n_images)."""
        imgs, state, first = self.item_inputs(it)
        human = "What action should the robot take to %s?" % it["language"] + "<|state|>" + "<|image|>" * len(imgs)
        conv = {"conversations": [{"from": "human", "value": human}], "image": imgs, "action": [], "state": state}
        tokens = self.proc.process_item(conv, training_mode=False)
        tokens.append(ACTION_START_TOKEN)
        return tokens, first, len(imgs)

    # ------------------------------------------------------------------ fast mode
    def is_first(self, it):
        hist = it.get("history") or []
        first = it.get("first_query", None)
        if first is None:  # fallback when the item carries no flag
            first = len(hist) == 0 or _same_frame(hist[-1], it)
        return bool(first)

    def item_arrays(self, it):
        """(uint8 images in prompt order, float64 state8, first_query) without PIL."""
        first = self.is_first(it)
        frames = ([] if first else [it["history"][-1]]) + [it]
        arrs = []
        for f in frames:
            for k in ("agent", "wrist"):
                a = np.asarray(f[k])
                if a.dtype != np.uint8 or a.shape != (RESOLUTION, RESOLUTION, 3):
                    raise ValueError("image %s must be uint8 %dx%dx3, got %s %s"
                                     % (k, RESOLUTION, RESOLUTION, a.dtype, a.shape))
                arrs.append(np.ascontiguousarray(a))
        state = np.asarray(it["state8"], dtype=np.float64).reshape(8).copy()
        return arrs, state, first

    def vq_encode(self, imgs_u8):
        """uint8 [n, H, W, 3] (numpy) -> int64 VQ codes [n, (H/16)*(W/16)], official ImageTokenizer math:
        x = float32(uint8 / 255.0 * 2 - 1) computed by numpy in float64 (a 256-entry table, so bitwise the official
        input; torch on GPU would divide by a scalar via a reciprocal), NCHW contiguous (the official per-image
        tensor is not channels-last for N=1, so its convolutions run on a contiguous NCHW copy), then
        encoder -> quant_conv -> nearest code."""
        torch = self.torch
        if not hasattr(self, "_vq_lut"):
            lut = ((np.arange(256, dtype=np.uint8) / 255.0) * 2 - 1).astype(np.float32)
            self._vq_lut = torch.from_numpy(lut).to(self.device)
        x = torch.from_numpy(imgs_u8).to(self.device).long()
        x = self._vq_lut[x].to(self.vq_dtype).permute(0, 3, 1, 2).contiguous()
        enc, act = self.vq.encoder, self._nonlinearity
        with torch.no_grad():
            h = enc.conv_in(x)  # Encoder.forward keeps every block output in a list; only the last one is used
            for i_level in range(enc.num_resolutions):
                for i_block in range(enc.num_res_blocks):
                    h = enc.down[i_level].block[i_block](h, None)
                    if len(enc.down[i_level].attn) > 0:
                        h = enc.down[i_level].attn[i_block](h)
                if i_level != enc.num_resolutions - 1:
                    h = enc.down[i_level].downsample(h)
            h = enc.mid.block_1(h, None)
            h = enc.mid.attn_1(h)
            h = enc.mid.block_2(h, None)
            h = enc.norm_out(h)
            h = act(h)
            h = enc.conv_out(h)
            h = self.vq.quant_conv(h)
            _, _, (_, _, idx) = self.vq.quantize(h)
        return idx.view(x.shape[0], -1)

    def image_token_lists(self, arrs):
        """Token lists (276 each) for a list of uint8 images; distinct images are VQ-encoded once, in fixed chunks."""
        import hashlib
        torch = self.torch
        keys, uniq, where = {}, [], []
        for a in arrs:
            k = hashlib.blake2b(a.tobytes(), digest_size=16).digest()
            if k not in keys:
                keys[k] = len(uniq)
                uniq.append(a)
            where.append(keys[k])
        C = self.args.vq_chunk
        codes = []
        for s in range(0, len(uniq), C):
            chunk = uniq[s:s + C]
            n = len(chunk)
            chunk = chunk + [chunk[-1]] * (C - n)  # fixed encoder shape: pad by repeating the last image
            codes.append(self.vq_encode(np.stack(chunk))[:n])
        codes = torch.cat(codes)
        bpe = self.img2bpe[codes].view(len(uniq), self.lat, self.lat)  # FlexAR...process_image, vectorized
        nl = torch.full((len(uniq), self.lat, 1), self.newline, device=bpe.device, dtype=bpe.dtype)
        body = torch.cat([bpe, nl], dim=2).view(len(uniq), -1).tolist()
        toks = [self.img_head + b + self.img_tail for b in body]
        return [toks[i] for i in where]

    def prompt_tokens(self, language, img_toks, state):
        """MMConvItemProcessor.process_item for the evaluation prompt, with precomputed image tokens; + 10004."""
        n = len(img_toks)
        key = (language, n)
        if key not in self._templates:
            from data.convertsation import Conversation
            conv = Conversation()
            conv.append_message(Conversation.roles[0], "What action should the robot take to %s?" % language
                                + "<|state|>" + "<|image|>" * n)
            text = conv.process()["conv"]
            self._templates[key] = self.proc.tokenizer.encode(text, bos=True, eos=False)
        out, k = [], 0
        for t in self._templates[key]:
            if t == self.tok_image:
                out += img_toks[k]
                k += 1
            elif t == self.tok_state:
                out += self.proc.process_state(state)["input_ids"]
            else:
                out.append(t)
        assert k == n
        out.append(ACTION_START_TOKEN)
        return out

    def fast_tokens(self, items):
        per = [self.item_arrays(it) for it in items]
        flat = [a for arrs, _, _ in per for a in arrs]
        img_toks = self.image_token_lists(flat)
        toks, extras, k = [], [], 0
        for it, (arrs, state, first) in zip(items, per):
            tk = self.prompt_tokens(it["language"], img_toks[k:k + len(arrs)], state)
            k += len(arrs)
            toks.append(tk)
            extras.append({"first_query": first, "n_images": len(arrs), "n_tokens": len(tk)})
        return toks, extras

    def fast_forward(self, toks):
        """LLM + action head in fixed batches of fast_batch per token length; padded rows are dropped."""
        out = np.zeros((len(toks), self.T, self.A), dtype=np.float32)
        groups = {}
        for i, tk in enumerate(toks):
            groups.setdefault(len(tk), []).append(i)
        Bf = self.args.fast_batch
        for _, idx in sorted(groups.items()):
            for s in range(0, len(idx), Bf):
                sub = idx[s:s + Bf]
                batch = [toks[i] for i in sub]
                batch += [batch[-1]] * (Bf - len(batch))
                out[sub] = self.forward_tokens(batch)[:len(sub)]
        return out

    def fast_infer(self, items):
        toks, extras = self.fast_tokens(items)
        return {"actions": self.unnorm(self.fast_forward(toks)), "extras": extras}

    def forward_tokens(self, tok_lists):
        """model.generate_action_head without generate() for equal-length token lists -> float32 [b, T, A].

        b=1 is bitwise the official computation: same causal SDPA forward (is_causal, no mask), same post-norm
        hidden states, same action-head call; the official generate() only adds the lm_head pass and one generated
        token that the head never reads (it takes the hidden states before the first 10004)."""
        torch = self.torch
        ids = torch.tensor(tok_lists, dtype=torch.int64, device=self.device)
        with torch.no_grad():  # generate() runs under no_grad; only the final-norm hidden states are needed
            h = self.model.model(input_ids=ids, use_cache=False, output_hidden_states=False,
                                 return_dict=True).last_hidden_state
        # the official code calls the action head outside no_grad (grad mode decides the nn.TransformerEncoder
        # kernel path), so do the same; the result is detached
        with torch.enable_grad():
            acts, ok = self.model.action_head(hidden_states=h, input_ids=ids, attention_mask=None,
                                              target_token_id=ACTION_START_TOKEN, eval=True)
        if not ok:
            raise RuntimeError("action head found no action-start token")
        return acts.detach().float().cpu().numpy().reshape(len(tok_lists), self.T, self.A)

    def official_one(self, tokens):
        """The official call (Chameleon_utils + model.generate_action_head), one item -> float32 [T, A]."""
        torch = self.torch
        ids = torch.tensor(tokens, dtype=torch.int64, device=self.model.device).unsqueeze(0)
        with contextlib.redirect_stdout(io.StringIO()):
            a = self.model.generate_action_head(ids, self.gen_cfg)
        return np.stack([a[i].cpu().float().detach().numpy() for i in range(len(a))])

    @staticmethod
    def unnorm(a):
        """Solver.unnorm_action_min_max on float32 input (float32 (a+1)/2, then float64), returned as float32."""
        a = np.asarray(a, dtype=np.float32)
        return ((a + 1) / 2 * (ACT_MAX - ACT_MIN + 1e-8) + ACT_MIN).astype(np.float32)


if __name__ == "__main__":
    base.main(RynnVLA)
