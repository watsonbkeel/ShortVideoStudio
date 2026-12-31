const { createApp } = Vue;

createApp({
  data() {
    return {
      authenticated: false,
      account: '',
      loginPassword: '',
      loginError: '',
      loginLoading: false,
      nav: 'projects',
      searchQuery: '',
      projects: [],
      currentProject: null,
      activeTab: 'plan',
      steps: [
        { key: 'plan', num: '①', label: '策划方案' },
        { key: 'anchor', num: '②', label: '首帧锚点' },
        { key: 'storyboard', num: '③', label: '分镜图审核' },
        { key: 'videos', num: '④', label: '视频分段试看' },
        { key: 'publish', num: '⑤', label: '封面首帧' },
        { key: 'final', num: '⑥', label: '成片与 COS 归档' },
        { key: 'copy', num: '⑦', label: '三平台发布文案' },
      ],
      platformDefs: [
        { key: 'xiaohongshu', icon: '📕', label: '小红书号', activeClass: 'bg-rose-600 text-white border-rose-600 shadow-sm' },
        { key: 'wechat_channels', icon: '📺', label: '微信视频号', activeClass: 'bg-emerald-600 text-white border-emerald-600 shadow-sm' },
        { key: 'douyin', icon: '🎵', label: '抖音号', activeClass: 'bg-slate-900 text-white border-slate-900 shadow-sm' },
      ],
      activePlatform: 'xiaohongshu',
      publishForm: {
        selected_cover: '',
        platforms: {
          xiaohongshu: { title: '', body: '', tags: '', pinned_comment: '' },
          wechat_channels: { title: '', body: '', tags: '', pinned_comment: '' },
          douyin: { title: '', body: '', tags: '', pinned_comment: '' },
        },
      },
      coverGenForm: { hook_text: '', no_person: true, count: 2, style_ref_id: 'cover_ref_default' },
      refiningCover: null,
      coverRefineFeedback: '',
      copyExtraHint: '',
      settings: { agy_models: [], llm_orchestrator: {}, cos: {}, weiyun: { folder_path: ['AI+小程序培训课件', '宣传', '寒假招生'], extract_code: 'chen' }, tailscale_ip: '' },
      settingsForm: {
        default_agent_model: 'gemini-4-neon-high',
        orch_provider: 'agy',
        orch_agy_effort: 'auto',
        orch_fallback_to_custom: false,
        orch_api_format: 'openai',
        orch_base_url: 'https://aitoken.men/v1',
        orch_api_key: '',
        orch_model: 'gpt-5.2',
        orch_reasoning_effort: 'high',
        orch_max_tokens: 16384,
        image_model: 'gpt-image-2.6-sunburst',
        image_concurrency: 4,
        image_base_url: '',
        image_api_key: '',
        job_model: 'seedance-2.5-job-w',
        sec_model: 'seedance-2.5-sec-a',
        video_base_url: '',
        video_api_key: '',
        cos_secret_id: '',
        cos_secret_key: '',
        cos_region: 'ap-guangzhou',
        cos_bucket: '',
        cos_prefix: 'short-videos/寒假招生',
        cos_custom_domain: '',
        cos_public_read: false,
        cos_sign_expire_hours: 168,
        weiyun_folder_str: 'AI+小程序培训课件/宣传/寒假招生',
        weiyun_code: 'chen',
        weiyun_auto_upload: false,
      },
      testingCustomLLM: false,
      customLLMTestResult: null,
      testingCos: false,
      cosTestResult: null,
      loadingCosBuckets: false,
      cosBuckets: [],
      liveVideoModels: [],
      newVideoModel: { id: '', billing: '按次计费', default_resolution: '720p', max_duration: 30, recommended_for: '' },
      weiyunStatus: { status: 'unknown', message: '尚未检测', has_qr: false, qr_url: null },
      weiyunQrLoading: false,
      weiyunPollTimer: null,
      pwdForm: { old_password: '', new_password: '' },
      assets: { avatars: [], outfits: [], voices: [], evidence: [], cover_refs: [] },
      newOutfitName: '',
      newOutfitDesc: '',

      // New project drawer
      showNewDrawer: false,
      creating: false,
      createError: '',
      newForm: {
        title: '',
        script: '',
        avatar_id: '',
        outfit_id: 'outfit_keep',
        voice_id: 'voice_real_5s',
        evidence_ids: [],
        agent_model: 'gemini-4-neon-high',
        storyboard_grid_mode: 'grid_4in1',
        extra_requirements: '',
      },

      // Project workspace states
      videoRenderTab: 'hybrid',
      planChoiceMode: 'hybrid_720p',
      storyboardGridMode: 'grid_4in1',
      selectedPlanOption: '',
      selectedPlanTitle: '',
      hybridMotionStyle: 'smooth_push',
      planFeedback: '',
      anchorFeedback: '',
      selectedFrame: null,
      frameFeedback: '',
      frameRefOverride: '',
      batchRefineMode: false,
      batchRefineQueue: [],
      batchCommonHint: '',
      jobProgress: null,
      elapsedSec: 0,
      elapsedTimer: null,
      selectedSegmentPaths: [],
      segmentFeedbacks: {},
      segmentModelOverrides: {},
      selectedVideoModel: '',
      selectedTalkingModel: '',
      selectedFinalPath: null,
      logs: [],
      sse: null,

      toast: { show: false, message: '', type: 'info' },
    };
  },

  computed: {
    filteredProjects() {
      const q = this.searchQuery.trim().toLowerCase();
      if (!q) return this.projects;
      return this.projects.filter(p => (p.title || '').toLowerCase().includes(q) || (p.id || '').toLowerCase().includes(q));
    },
    isRunning() {
      return this.currentProject?.job?.status === 'running';
    },
    readyBatchCount() {
      const hasCommon = (this.batchCommonHint || '').trim().length > 0;
      if (hasCommon) return this.batchRefineQueue.length;
      return this.batchRefineQueue.filter(it => (it.feedback || '').trim().length > 0).length;
    },
    anchorFrame() {
      const frames = this.currentProject?.frames || [];
      return frames.find(f => f.filename.startsWith('01_')) || frames[0] || null;
    },
    primaryFinal() {
      const finals = this.currentProject?.videos?.finals || [];
      if (!finals.length) return null;
      if (this.selectedFinalPath) {
        const hit = finals.find(f => f.rel_path === this.selectedFinalPath);
        if (hit) return hit;
      }
      return finals[0];
    },
    activeFinalCos() {
      const p = this.currentProject;
      if (!p) return null;
      if (this.primaryFinal && p.cos_files && p.cos_files[this.primaryFinal.rel_path]) {
        return p.cos_files[this.primaryFinal.rel_path];
      }
      if (p.cos && p.cos.url) {
        if (!p.cos.rel_path || !this.primaryFinal || p.cos.rel_path === this.primaryFinal.rel_path) {
          return p.cos;
        }
      }
      return null;
    },
  },

  async mounted() {
    window.addEventListener('storage', e => {
      if (e.key === 'svs-auth-change') this.resetSession();
    });
    window.addEventListener('pageshow', e => { if (e.persisted) this.resetSession(); });
    const st = await this.api('/api/auth/status');
    if (st?.authenticated) {
      this.account = st.account;
      await this.bootstrap();
      this.authenticated = true;
    }
  },

  methods: {
    notify(message, type = 'info') {
      this.toast = { show: true, message, type };
      clearTimeout(this._toastTimer);
      this._toastTimer = setTimeout(() => { this.toast.show = false; }, 3500);
    },

    async api(url, opts = {}) {
      const headers = new Headers(opts.headers);
      if (opts.body && !(opts.body instanceof FormData)) headers.set('Content-Type', 'application/json');
      if (this.account) headers.set('X-Studio-Account', this.account);
      const res = await fetch(url, { credentials: 'same-origin', ...opts, headers });
      if (res.status === 401 && this.account) {
        this.resetSession();
        throw new Error('登录状态已改变，请重新登录');
      }
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        let msg = `请求失败 (${res.status})`;
        if (typeof data.detail === 'string' && data.detail) {
          msg = data.detail;
        } else if (Array.isArray(data.detail)) {
          msg = data.detail.map(it => it.msg || JSON.stringify(it)).join('；');
        }
        throw new Error(msg);
      }
      return data;
    },

    async login() {
      this.loginError = '';
      this.loginLoading = true;
      try {
        const result = await this.api('/api/auth/login', { method: 'POST', body: JSON.stringify({ password: this.loginPassword }) });
        this.account = result.account;
        this.loginPassword = '';
        this.broadcastAuthChange();
        await this.bootstrap();
        this.authenticated = true;
      } catch (e) {
        this.loginError = e.message;
      } finally {
        this.loginLoading = false;
      }
    },

    broadcastAuthChange() {
      try { localStorage.setItem('svs-auth-change', String(Date.now())); } catch (_) {}
    },

    resetSession() {
      this.closeSse();
      this.stopElapsedTimer();
      clearInterval(this.weiyunPollTimer);
      this.authenticated = false;
      this.showNewDrawer = false;
      this.currentProject = null;
      this.projects = [];
      window.location.replace(window.location.pathname);
    },

    async logout() {
      try {
        await this.api('/api/auth/logout', { method: 'POST' });
        this.broadcastAuthChange();
        this.resetSession();
      } catch (_) { this.notify('退出失败，请检查网络后重试', 'error'); }
    },

    async bootstrap() {
      await Promise.all([this.loadSettings(), this.loadAssets(), this.loadProjects()]);
      if (this.account !== 'owner') this.steps.find(s => s.key === 'final').label = '成片与下载';
      const query = new URLSearchParams(window.location.search);
      const id = query.get('project');
      if (id && this.projects.some(p => p.id === id)) {
        await this.openProject(id);
        const tab = query.get('tab');
        if (this.steps.some(s => s.key === tab)) this.activeTab = tab;
        else if (!this.currentProject?.videos?.finals?.length && this.currentProject?.hybrid?.clips?.length) this.activeTab = 'videos';
      }
    },

    async loadSettings() {
      const s = await this.api('/api/settings');
      if (!s) return;
      this.settings = s;
      this.weiyunStatus = s.weiyun_runtime || this.weiyunStatus;
      const orch = s.llm_orchestrator || {};
      const cos = s.cos || {};
      this.settingsForm = {
        default_agent_model: s.default_agent_model || 'gemini-4-neon-high',
        orch_provider: orch.provider || 'agy',
        orch_agy_effort: orch.agy_effort || 'auto',
        orch_fallback_to_custom: !!orch.fallback_to_custom,
        orch_api_format: orch.api_format || 'openai',
        orch_base_url: orch.base_url || 'https://aitoken.men/v1',
        orch_api_key: '',
        orch_model: orch.model || 'gpt-5.2',
        orch_reasoning_effort: orch.reasoning_effort || 'high',
        orch_max_tokens: orch.max_tokens || 16384,
        image_model: s.image_provider?.default_model || 'gpt-image-2.6-sunburst',
        image_concurrency: s.image_provider?.max_concurrency || 4,
        image_base_url: s.image_provider?.base_url || '',
        image_api_key: '',
        job_model: s.default_video_strategy?.job_model || 'seedance-2.5-job-w',
        sec_model: s.default_video_strategy?.sec_model || 'seedance-2.5-sec-a',
        video_base_url: s.video_provider?.base_url || '',
        video_api_key: '',
        video_models: s.video_provider?.models || {},
        cos_secret_id: cos.secret_id || '',
        cos_secret_key: '',
        cos_region: cos.region || 'ap-guangzhou',
        cos_bucket: cos.bucket || '',
        cos_prefix: cos.prefix || 'short-videos/寒假招生',
        cos_custom_domain: cos.custom_domain || '',
        cos_public_read: !!cos.public_read,
        cos_sign_expire_hours: cos.sign_expire_hours || 168,
        weiyun_folder_str: (s.weiyun?.folder_path || ['AI+小程序培训课件', '宣传', '寒假招生']).join('/'),
        weiyun_code: s.weiyun?.extract_code || 'chen',
        weiyun_auto_upload: s.weiyun?.auto_upload === true,
      };
    },

    async loadAssets() {
      const a = await this.api('/api/assets');
      if (a) {
        this.assets = a;
        const refs = a.cover_refs || [];
        if (refs.length > 0 && this.coverGenForm.style_ref_id !== 'none') {
          const exists = refs.some(r => r.id === this.coverGenForm.style_ref_id);
          if (!exists) {
            const defRef = refs.find(r => r.is_default) || refs[0];
            this.coverGenForm.style_ref_id = defRef.id;
          }
        }
      }
    },

    async loadProjects() {
      const res = await this.api('/api/projects');
      if (res) this.projects = res.projects || [];
    },

    switchNav(tab) {
      this.nav = tab;
      if (tab !== 'projects') {
        this.closeProject();
      }
    },

    goHome() {
      this.nav = 'projects';
      this.closeProject();
    },

    openNewDrawer() {
      const defAv = this.assets.avatars.find(x => x.is_default) || this.assets.avatars[0];
      const defOut = this.assets.outfits.find(x => x.is_default) || this.assets.outfits[0];
      const defVo = this.assets.voices.find(x => x.is_default) || this.assets.voices[0];
      this.selectedVideoModel = '';
      this.selectedTalkingModel = '';
      this.newForm = {
        title: '',
        script: '',
        avatar_id: defAv?.id || '',
        outfit_id: defOut?.id || 'outfit_keep',
        voice_id: defVo?.id || '',
        evidence_ids: [],
        agent_model: this.settings.default_agent_model || 'gemini-4-neon-high',
        storyboard_grid_mode: 'grid_4in1',
        extra_requirements: '',
      };
      this.createError = '';
      this.showNewDrawer = true;
    },

    async createProject() {
      this.creating = true;
      this.createError = '';
      try {
        const created = await this.api('/api/projects', {
          method: 'POST',
          body: JSON.stringify({
            ...this.newForm,
            image_model: this.settingsForm.image_model,
            video_strategy: {
              mode: 'cost_optimal_30s',
              job_model: this.settingsForm.job_model,
              sec_model: this.settingsForm.sec_model,
              video_model: this.selectedVideoModel || '',
              talking_model: this.selectedTalkingModel || '',
            },
            auto_start_plan: true,
          }),
        });
        if (!created || !created.id) return;
        this.showNewDrawer = false;
        this.notify(created.job?.status === 'running' ? '项目已创建，正在生成分镜方案' : '项目已创建');
        await this.loadProjects();
        await this.openProject(created.id);
      } catch (e) {
        this.createError = e.message || '创建失败，请检查网络或重试';
        this.notify(this.createError, 'error');
      } finally {
        this.creating = false;
      }
    },

    async deleteProject(p) {
      if (!confirm(`确认将项目「${p.title}」移至回收站吗？`)) return;
      try {
        await this.api(`/api/projects/${encodeURIComponent(p.id)}`, { method: 'DELETE' });
        this.notify('已移至 _studio/_trash');
        await this.loadProjects();
      } catch (e) {
        this.notify(e.message, 'error');
      }
    },

    async openProject(projectId) {
      this.nav = 'projects';
      this.selectedFrame = null;
      this.batchRefineMode = false;
      this.batchRefineQueue = [];
      this.batchCommonHint = '';
      this.selectedFinalPath = null;
      await this.loadProjectDetail(projectId, true);
      this.connectSse(projectId);
    },

    closeProject() {
      this.closeSse();
      this.stopElapsedTimer();
      this.currentProject = null;
      this.selectedFrame = null;
      this.batchRefineMode = false;
      this.batchRefineQueue = [];
      this.jobProgress = null;
      this.loadProjects();
    },

    syncElapsedTimer() {
      if (this.currentProject?.job?.status === 'running' && this.currentProject.job.started_at) {
        const started = this.currentProject.job.started_at;
        this.elapsedSec = Math.max(0, Math.floor(Date.now() / 1000 - started));
        if (!this.elapsedTimer) {
          this._pollTick = 0;
          this.elapsedTimer = setInterval(() => {
            if (this.currentProject?.job?.status === 'running' && this.currentProject.job.started_at) {
              this.elapsedSec = Math.max(0, Math.floor(Date.now() / 1000 - this.currentProject.job.started_at));
              // Fallback sync every 8s in case SSE dropped during a long-running task
              this._pollTick = (this._pollTick || 0) + 1;
              if (this._pollTick % 8 === 0 && this.currentProject?.id) {
                this.loadProjectDetail(this.currentProject.id, false).catch(() => {});
              }
            } else {
              this.stopElapsedTimer();
            }
          }, 1000);
        }
      } else {
        this.stopElapsedTimer();
      }
    },

    stopElapsedTimer() {
      if (this.elapsedTimer) {
        clearInterval(this.elapsedTimer);
        this.elapsedTimer = null;
      }
      this.elapsedSec = 0;
    },

    async loadProjectDetail(projectId, autoSelectTab = false) {
      const d = await this.api(`/api/projects/${encodeURIComponent(projectId)}`);
      if (!d) return;
      this.currentProject = d;
      this.logs = d.logs || [];
      this.jobProgress = d.job?.progress || null;
      this.syncElapsedTimer();

      // Sync chosen video mode & plan option
      this.planChoiceMode = d.video_mode || 'hybrid_720p';
      this.storyboardGridMode = d.storyboard_grid_mode || 'grid_4in1';
      this.selectedPlanOption = d.selected_plan_option || '';
      this.selectedPlanTitle = d.selected_plan_title || '';
      this.selectedVideoModel = d.video_strategy?.video_model || '';
      this.selectedTalkingModel = d.video_strategy?.talking_model || '';
      if (!this.selectedPlanOption && d.plan_options && d.plan_options.length > 0) {
        const matched = d.plan_options.find(o => o.video_mode === this.planChoiceMode) || d.plan_options[0];
        if (matched) {
          this.selectedPlanOption = matched.key;
          this.selectedPlanTitle = matched.title;
        }
      }
      if (autoSelectTab) {
        this.videoRenderTab = this.planChoiceMode === 'full_ai' ? 'full_ai' : 'hybrid';
      }

      if (d.publish) {
        this.publishForm = JSON.parse(JSON.stringify(d.publish));
      }
      if (this.selectedFrame) {
        const updated = (d.frames || []).find(f => f.filename === this.selectedFrame.filename);
        this.selectedFrame = updated || null;
      }
      // Refresh thumbnail URLs for queued batch items
      if (this.batchRefineQueue.length > 0) {
        const fmap = new Map((d.frames || []).map(f => [f.filename, f]));
        this.batchRefineQueue.forEach(item => {
          const fresh = fmap.get(item.filename);
          if (fresh) {
            item.url = fresh.url;
            item.index = fresh.index;
            item.time_label = fresh.time_label;
          }
        });
      }
      if (!this.selectedSegmentPaths.length && d.videos?.segments?.length) {
        this.selectedSegmentPaths = d.videos.segments.map(s => s.rel_path);
      }
      if (autoSelectTab) {
        const st = d.stage;
        if (st === 'weiyun_done' || st === 'final_ready') this.activeTab = 'final';
        else if (st === 'video_review') this.activeTab = 'videos';
        else if (st === 'storyboard_review') this.activeTab = 'storyboard';
        else if (st === 'anchor_review') this.activeTab = 'anchor';
        else this.activeTab = 'plan';
      }
      this.$nextTick(() => this.scrollLogs());
    },

    async refreshCurrentProject() {
      if (this.currentProject) await this.loadProjectDetail(this.currentProject.id, false);
    },

    connectSse(projectId) {
      this.closeSse();
      const es = new EventSource(`/api/projects/${encodeURIComponent(projectId)}/events`);
      es.onmessage = (e) => {
        try {
          const ev = JSON.parse(e.data);
          if (ev.progress) {
            this.jobProgress = ev.progress;
          }
          if (ev.level !== 'PROGRESS' || ev.refresh) {
            this.logs.push(ev);
            if (this.logs.length > 300) this.logs.shift();
            this.$nextTick(() => this.scrollLogs());
          }
          if (ev.refresh) {
            this.loadProjectDetail(projectId, false);
          }
        } catch {}
      };
      this.sse = es;
    },

    closeSse() {
      if (this.sse) {
        this.sse.close();
        this.sse = null;
      }
    },

    scrollLogs() {
      const el = this.$refs.logBox;
      if (el) el.scrollTop = el.scrollHeight;
    },

    isStepDone(stepKey) {
      const p = this.currentProject;
      if (!p) return false;
      if (stepKey === 'plan') return !!p.plan_md;
      if (stepKey === 'anchor') return p.frames.length >= 1;
      if (stepKey === 'storyboard') return p.frames.length >= 4;
      if (stepKey === 'videos') return p.videos.segments.length > 0;
      if (stepKey === 'final') return (p.videos?.finals?.length || 0) > 0;
      if (stepKey === 'publish') {
        const hasCov = (p.covers || []).length > 0;
        const hasCopy = Object.values(p.publish?.platforms || {}).some(v => (v?.title || '').trim());
        return hasCov && hasCopy;
      }
      return false;
    },

    // ---- Step 1 Plan Choice & Mode ----
    async savePlanChoice(silent = false) {
      if (!this.currentProject) return;
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/plan-choice`, {
          method: 'PUT',
          body: JSON.stringify({
            video_mode: this.planChoiceMode,
            selected_plan_option: this.selectedPlanOption,
            selected_plan_title: this.selectedPlanTitle,
            video_model: this.selectedVideoModel || '',
            talking_model: this.selectedTalkingModel || '',
          }),
        });
        this.currentProject.video_mode = this.planChoiceMode;
        this.currentProject.selected_plan_option = this.selectedPlanOption;
        this.currentProject.selected_plan_title = this.selectedPlanTitle;
        this.videoRenderTab = this.planChoiceMode === 'full_ai' ? 'full_ai' : 'hybrid';
        if (!silent) {
          const label = this.selectedPlanTitle || (this.planChoiceMode === 'full_ai' ? '全片 AI 模式' : '仅真人口播·极省混合模式');
          this.notify(`已选择：${label}`);
        }
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async selectPlanOption(opt) {
      this.selectedPlanOption = opt.key;
      this.selectedPlanTitle = opt.title;
      this.planChoiceMode = opt.video_mode || 'full_ai';
      await this.savePlanChoice(false);
    },

    async setVideoMode(mode) {
      this.planChoiceMode = mode;
      const opts = this.currentProject?.plan_options || [];
      const cur = opts.find(o => o.key === this.selectedPlanOption);
      if (cur && cur.video_mode !== mode) {
        const hit = opts.find(o => o.video_mode === mode);
        this.selectedPlanOption = hit ? hit.key : '';
        this.selectedPlanTitle = hit ? hit.title : '';
      }
      await this.savePlanChoice(false);
    },

    // ---- Gated Actions ----
    async triggerPlan(feedback) {
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/actions/plan`, {
          method: 'POST', body: JSON.stringify({ feedback }),
        });
        this.planFeedback = '';
        this.notify('已提交分镜策划任务');
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async confirmPlanAndMakeAnchor() {
      await this.savePlanChoice(true);
      this.activeTab = 'anchor';
      await this.triggerAnchor('');
    },

    async triggerAnchor(feedback) {
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/actions/anchor`, {
          method: 'POST', body: JSON.stringify({ feedback }),
        });
        this.anchorFeedback = '';
        this.notify('正在生成首帧锚点图...');
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async confirmAnchorAndBatch() {
      this.activeTab = 'storyboard';
      await this.triggerStoryboardBatch();
    },

    async saveStoryboardMode() {
      if (!this.currentProject) return;
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/storyboard-mode`, {
          method: 'PUT',
          body: JSON.stringify({ storyboard_grid_mode: this.storyboardGridMode }),
        });
        this.currentProject.storyboard_grid_mode = this.storyboardGridMode;
        this.notify(
          this.storyboardGridMode === 'grid_4in1'
            ? '已切换为 ⚡ 4合1 省钱四宫格切图模式（网页只展示切好的单张画面）'
            : '已切换为 🎯 逐帧单张高清模式'
        );
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async triggerStoryboardBatch() {
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/actions/storyboard`, { method: 'POST' });
        this.notify('已启动 4 并发批量生成每 2 秒分镜图');
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    setStoryboardEditMode(isBatch) {
      this.batchRefineMode = isBatch;
      if (isBatch) {
        this.selectedFrame = null;
      }
    },

    getBatchItem(filename) {
      return this.batchRefineQueue.find(it => it.filename === filename) || null;
    },

    isFrameHighlighted(fr) {
      if (this.batchRefineMode) return !!this.getBatchItem(fr.filename);
      return !!(this.selectedFrame && this.selectedFrame.filename === fr.filename);
    },

    onFrameCardClick(fr) {
      if (this.batchRefineMode) {
        const idx = this.batchRefineQueue.findIndex(it => it.filename === fr.filename);
        if (idx >= 0) {
          this.batchRefineQueue.splice(idx, 1);
        } else {
          this.batchRefineQueue.push({
            filename: fr.filename,
            index: fr.index,
            time_label: fr.time_label,
            url: fr.url,
            feedback: '',
            ref_override: '',
          });
        }
      } else {
        this.selectFrame(fr);
      }
    },

    addCurrentFrameToBatch() {
      if (!this.selectedFrame) return;
      const fr = this.selectedFrame;
      let existing = this.getBatchItem(fr.filename);
      if (!existing) {
        existing = {
          filename: fr.filename,
          index: fr.index,
          time_label: fr.time_label,
          url: fr.url,
          feedback: (this.frameFeedback || '').trim(),
          ref_override: this.frameRefOverride || '',
        };
        this.batchRefineQueue.push(existing);
      } else {
        if ((this.frameFeedback || '').trim()) existing.feedback = this.frameFeedback.trim();
        if (this.frameRefOverride) existing.ref_override = this.frameRefOverride;
      }
      this.frameFeedback = '';
      this.frameRefOverride = '';
      this.batchRefineMode = true;
      this.selectedFrame = null;
      this.notify(`已将第 ${String(fr.index).padStart(2, '0')} 帧加入批量修改队列`);
    },

    removeBatchItem(filename) {
      this.batchRefineQueue = this.batchRefineQueue.filter(it => it.filename !== filename);
    },

    appendBatchItemHint(item, hint) {
      item.feedback = (item.feedback || '').trim() ? `${item.feedback.trim()}；${hint}` : hint;
    },

    applyCommonBatchHint() {
      const h = (this.batchCommonHint || '').trim();
      if (!h) return;
      this.batchRefineQueue.forEach(it => this.appendBatchItemHint(it, h));
      this.batchCommonHint = '';
      this.notify(`已将公共修改意见追加至全部 ${this.batchRefineQueue.length} 张选中分镜`);
    },

    async submitBatchRefine() {
      const common = (this.batchCommonHint || '').trim();
      const valid = this.batchRefineQueue
        .map(it => {
          const own = (it.feedback || '').trim();
          const merged = own && common ? `${own}；${common}` : (own || common);
          return {
            filename: it.filename,
            feedback: merged,
            ref_override: it.ref_override || null,
          };
        })
        .filter(it => it.feedback.length > 0);
      if (!valid.length) {
        this.notify('请先在下方为选中的图片填写修改意见，或在上方填写公共修改意见', 'error');
        return;
      }
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/frames/batch-refine`, {
          method: 'POST',
          body: JSON.stringify({ items: valid, max_concurrency: 4 }),
        });
        this.notify(`已提交 ${valid.length} 张分镜图 4 并发批量精修！`);
        const submittedSet = new Set(valid.map(v => v.filename));
        this.batchRefineQueue = this.batchRefineQueue.filter(it => !submittedSet.has(it.filename));
        this.batchCommonHint = '';
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    selectFrame(fr) {
      this.selectedFrame = fr;
      this.frameFeedback = '';
      this.frameRefOverride = '';
    },

    appendFrameHint(hint) {
      this.frameFeedback = this.frameFeedback ? `${this.frameFeedback}；${hint}` : hint;
    },

    async refineSelectedFrame(useAgent = false) {
      if (!this.selectedFrame || !this.frameFeedback.trim()) return;
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/frames/${encodeURIComponent(this.selectedFrame.filename)}/refine`, {
          method: 'POST',
          body: JSON.stringify({
            feedback: this.frameFeedback.trim(),
            ref_override: this.frameRefOverride || null,
            use_agent: useAgent,
          }),
        });
        this.frameFeedback = '';
        this.notify(`正在单帧重绘 ${this.selectedFrame.filename}...`);
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async rollbackFrame(filename, historyFilename) {
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/frames/${encodeURIComponent(filename)}/rollback`, {
          method: 'POST', body: JSON.stringify({ history_filename: historyFilename }),
        });
        this.notify('已回滚至所选历史版本');
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async deleteSelectedFrame() {
      if (!this.selectedFrame) return;
      const fr = this.selectedFrame;
      if (!window.confirm(`确定删除第 ${String(fr.index).padStart(2, '0')} 帧（${fr.filename}）吗？删除后可点击“补全/批量生图”重新生成。`)) return;
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/frames/${encodeURIComponent(fr.filename)}`, { method: 'DELETE' });
        this.selectedFrame = null;
        await this.refreshCurrentProject();
        this.notify(`已删除 ${fr.filename}，可重新生成该帧`);
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async replaceSelectedFrame(sourceFilename) {
      if (!this.selectedFrame || !sourceFilename) return;
      const target = this.selectedFrame;
      if (sourceFilename === target.filename) return;
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/frames/${encodeURIComponent(target.filename)}/replace`, {
          method: 'POST', body: JSON.stringify({ source_filename: sourceFilename }),
        });
        await this.refreshCurrentProject();
        this.selectedFrame = this.currentProject.frames.find(f => f.filename === target.filename) || null;
        this.notify(`已用第 ${sourceFilename.split('_')[0]} 帧替代第 ${String(target.index).padStart(2, '0')} 帧`);
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async uploadSelectedFrame(event) {
      if (!this.selectedFrame || !event.target.files?.length) return;
      const fr = this.selectedFrame;
      const file = event.target.files[0];
      const form = new FormData();
      form.append('file', file);
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/frames/${encodeURIComponent(fr.filename)}/upload`, {
          method: 'POST', body: form,
        });
        this.notify(`已上传并替代 ${fr.filename}`);
        event.target.value = '';
        await this.refreshCurrentProject();
        this.selectedFrame = this.currentProject.frames.find(f => f.filename === fr.filename) || null;
      } catch (e) {
        event.target.value = '';
        this.notify(e.message, 'error');
      }
    },

    async confirmStoryboardAndGenVideos() {
      this.activeTab = 'videos';
      if (this.planChoiceMode === 'full_ai') {
        this.videoRenderTab = 'full_ai';
        await this.triggerVideos();
      } else {
        this.videoRenderTab = 'hybrid';
        this.notify('已进入「极省混合 720P」模式，请确认口播/动效段后点击生成混合包或免费动效');
      }
    },

    async triggerVideos() {
      try {
        await this.savePlanChoice(true);
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/actions/videos`, {
          method: 'POST',
          body: JSON.stringify({ model: this.selectedVideoModel || null }),
        });
        this.notify(`已启动视频分段生成${this.selectedVideoModel ? `（模型：${this.selectedVideoModel}）` : ''}！`);
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async refineSegment(segName, patchMode) {
      const fb = (this.segmentFeedbacks[segName] || '').trim();
      if (!fb) return;
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/segments/${encodeURIComponent(segName)}/refine`, {
          method: 'POST',
          body: JSON.stringify({
            feedback: fb,
            model_override: this.segmentModelOverrides[segName] || null,
            patch_mode: patchMode,
          }),
        });
        this.segmentFeedbacks[segName] = '';
        this.notify(`已提交分段 ${segName} 精修任务`);
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async mergeSelectedSegments() {
      if (!this.publishForm.selected_cover) {
        this.activeTab = 'publish';
        this.notify('合并前请先生成封面，并点击「设为视频首帧」', 'error');
        return;
      }
      this.activeTab = 'final';
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/actions/merge`, {
          method: 'POST',
          body: JSON.stringify({
            segment_rel_paths: this.selectedSegmentPaths,
            auto_upload_weiyun: false,
          }),
        });
        this.notify('正在均衡响度合成为本地完整成片（完成后可直接下载，微云可单独上传）...');
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    getFinalCos(relPath) {
      const p = this.currentProject;
      if (!p || !relPath) return null;
      if (p.cos_files && p.cos_files[relPath] && p.cos_files[relPath].url) {
        return p.cos_files[relPath];
      }
      if (p.cos && p.cos.url && p.cos.rel_path === relPath) {
        return p.cos;
      }
      return null;
    },

    async uploadToCos(relPathOverride = null) {
      try {
        const targetRel = relPathOverride || this.primaryFinal?.rel_path;
        if (targetRel) this.selectedFinalPath = targetRel;
        const q = targetRel ? `?rel_path=${encodeURIComponent(targetRel)}` : '';
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/actions/upload-cos${q}`, { method: 'POST' });
        this.notify('正在上传完整成片至腾讯云 COS...');
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async uploadToWeiyun() {
      try {
        const q = this.primaryFinal ? `?rel_path=${encodeURIComponent(this.primaryFinal.rel_path)}` : '';
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/actions/upload-weiyun${q}`, { method: 'POST' });
        this.notify('正在上传至腾讯微云固定目录并生成提取码 chen 链接...');
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async cancelCurrentJob() {
      if (!this.currentProject) return;
      await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/actions/cancel`, { method: 'POST' });
      this.notify('已发送中止指令');
      await this.refreshCurrentProject();
    },

    // ---- Hybrid 720P Mode Actions ----
    async toggleFrameMode(fr) {
      const nextMode = fr.mode === 'talking' ? 'motion' : 'talking';
      fr.mode = nextMode;
      try {
        const res = await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/frame-modes`, {
          method: 'PUT',
          body: JSON.stringify({ frame_modes: { [fr.filename]: nextMode } }),
        });
        if (res && res.hybrid) {
          this.currentProject.hybrid = res.hybrid;
        }
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async saveVoice(id, block = null) {
      const p = this.currentProject;
      const lines = { ...(p.motion_lines || {}) };
      if (block) {
        const value = prompt('本段实际朗读的台词（清空恢复分镜稿）', block.narration);
        if (value === null) return;
        lines[String(block.block_index)] = value;
      }
      try {
        await this.api(`/api/projects/${encodeURIComponent(p.id)}/hybrid/voice`, {
          method: 'PUT', body: JSON.stringify({ voice_id: id, motion_lines: lines }),
        });
        this.notify('已保存。受影响的动效会按新设置重新配音');
      } catch (e) { this.notify(e.message, 'error'); }
      await this.refreshCurrentProject();
    },
    async dubMotion(block = null) {
      try {
        const query = block ? `?block_index=${block}` : '';
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/actions/hybrid-dub${query}`, { method:'POST' });
        this.notify('正在本机配音，并由项目模型审片校时');
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },
    async triggerHybridRender(motionOnly) {
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/actions/hybrid-render`, {
          method: 'POST',
          body: JSON.stringify({ motion_only: motionOnly, sec_per_frame: 2.0, motion_style: this.hybridMotionStyle }),
        });
        this.notify(motionOnly ? '正在生成 720P 动效、本机配音并检查同步...' : '已启动极省混合模式：720P动效 + 单次口播AI...');
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async exportJianyingZip() {
      try {
        const res = await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/actions/export-jianying`, { method: 'POST' });
        this.notify(`剪映素材包已刷新：${res.filename} (${res.size_mb} MB)`);
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async uploadHybridAudio(event, relPath) {
      const file = event.target.files?.[0];
      if (!file) return;
      const fd = new FormData();
      fd.append('rel_path', relPath);
      fd.append('file', file);
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/hybrid/mux-audio`, { method: 'POST', body: fd });
        this.notify('自录音频已响度均衡并合入该 720P 动效段！');
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
      event.target.value = '';
    },

    async mergeHybridClips() {
      if (!this.publishForm.selected_cover) {
        this.activeTab = 'publish';
        this.notify('合并前请先生成封面，并点击「设为视频首帧」', 'error');
        return;
      }
      const { blocks, clips: available } = this.currentProject.hybrid;
      const clips = blocks.map(b => available.find(c => c.filename === b.output_filename));
      const missing = blocks.filter((b, i) => !clips[i]);
      if (missing.length) {
        this.notify(`缺少第 ${missing.map(b => b.block_index).join('、')} 段。请补齐后再合并，或仅给现有动效配音。`, 'error');
        return;
      }
      if (!clips.length) {
        this.notify('暂无可合并的序号片段（01_~99_）', 'error');
        return;
      }
      this.activeTab = 'final';
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/actions/merge`, {
          method: 'POST',
          body: JSON.stringify({
            segment_rel_paths: clips.map(c => c.rel_path),
            auto_upload_weiyun: false,
          }),
        });
        this.notify('正在将全部 720P 混合序号段合成为本地完整 MP4...');
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async uploadCoverStyleRef(event) {
      const file = event.target.files?.[0];
      if (!file) return;
      const name = prompt('给这张封面风格参考图起个名字：', file.name.replace(/\.[^.]+$/, '')) || file.name;
      const fd = new FormData();
      fd.append('category', 'cover_refs');
      fd.append('name', name);
      fd.append('file', file);
      try {
        const added = await this.api('/api/assets/upload', { method: 'POST', body: fd });
        await this.loadAssets();
        if (added && added.id) {
          this.coverGenForm.style_ref_id = added.id;
        }
        this.notify('封面风格参考图已上传并设为本次参考！');
      } catch (e) { this.notify(e.message, 'error'); }
      event.target.value = '';
    },

    async deleteCoverStyleRef(id) {
      if (!confirm('确认删除该封面风格参考图？')) return;
      try {
        await this.api(`/api/assets/cover_refs/${id}`, { method: 'DELETE' });
        await this.loadAssets();
        this.notify('已删除风格参考图');
      } catch (e) { this.notify(e.message, 'error'); }
    },

    // ---- Step 6: Covers & 3-Platform Publishing ----
    async generateCovers() {
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/actions/generate-covers`, {
          method: 'POST',
          body: JSON.stringify(this.coverGenForm),
        });
        this.notify(`正在并发生成 ${this.coverGenForm.count} 套高清封面...`);
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async selectMainCover(relPath) {
      this.publishForm.selected_cover = relPath;
      await this.savePublishData('已设为主发布封面');
    },

    async selectVideoCover(relPath) {
      this.publishForm.selected_cover = relPath;
      await this.savePublishData('已设为视频首帧封面；之后合并成片会自动纳入开头');
    },

    openCoverRefine(cov) {
      this.refiningCover = cov;
      this.coverRefineFeedback = '';
    },

    async submitCoverRefine() {
      if (!this.refiningCover || !this.coverRefineFeedback.trim()) return;
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/covers/refine`, {
          method: 'POST',
          body: JSON.stringify({ rel_path: this.refiningCover.rel_path, feedback: this.coverRefineFeedback.trim() }),
        });
        this.coverRefineFeedback = '';
        this.refiningCover = null;
        this.notify('正在按意见重绘该封面（旧版已备份）...');
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async uploadCustomCover(event) {
      const file = event.target.files?.[0];
      if (!file) return;
      const fd = new FormData();
      fd.append('file', file);
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/covers/upload`, { method: 'POST', body: fd });
        this.notify('自定义封面已上传并设为主封面');
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
      event.target.value = '';
    },

    async generatePublishCopy() {
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/actions/publish-copy`, {
          method: 'POST',
          body: JSON.stringify({ feedback: this.copyExtraHint }),
        });
        this.copyExtraHint = '';
        this.notify('Antigravity (Neon High) 正在生成小红书 / 视频号 / 抖音三平台文案...');
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async savePublishData(msg = '三平台文案与封面设置已保存') {
      try {
        await this.api(`/api/projects/${encodeURIComponent(this.currentProject.id)}/publish`, {
          method: 'PUT',
          body: JSON.stringify({
            selected_cover: this.publishForm.selected_cover,
            platforms: this.publishForm.platforms,
          }),
        });
        this.notify(msg);
        await this.refreshCurrentProject();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    copyFullPlatformPack(plKey) {
      const p = this.publishForm.platforms[plKey] || {};
      const parts = [p.title, p.body, p.tags].filter(x => (x || '').trim());
      if (!parts.length) {
        this.notify('当前平台暂无文案，请先生成或填写', 'error');
        return;
      }
      this.copyText(parts.join('\n\n'), '已复制该平台完整发布包（标题 + 正文 + 标签）');
    },

    // ---- Assets ----
    async uploadAssetFile(event, category) {
      const file = event.target.files?.[0];
      if (!file) return;
      const name = prompt('给这个素材起个易识别的名字：', file.name.replace(/\.[^.]+$/, '')) || file.name;
      const fd = new FormData();
      fd.append('category', category);
      fd.append('name', name);
      fd.append('file', file);
      try {
        await this.api('/api/assets/upload', { method: 'POST', body: fd });
        this.notify('素材上传成功');
        await this.loadAssets();
      } catch (e) { this.notify(e.message, 'error'); }
      event.target.value = '';
    },

    async addTextOutfit() {
      if (!this.newOutfitName.trim() || !this.newOutfitDesc.trim()) return;
      try {
        await this.api('/api/assets/outfits/text', {
          method: 'POST',
          body: JSON.stringify({ name: this.newOutfitName, description: this.newOutfitDesc }),
        });
        this.newOutfitName = '';
        this.newOutfitDesc = '';
        this.notify('已添加穿搭预设');
        await this.loadAssets();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async setDefaultAsset(category, id) {
      await this.api(`/api/assets/${category}/${id}/default`, { method: 'POST' });
      await this.loadAssets();
    },

    async deleteAsset(category, id) {
      if (!confirm('确认删除该素材？')) return;
      await this.api(`/api/assets/${category}/${id}`, { method: 'DELETE' });
      await this.loadAssets();
    },

    // ---- Settings & Weiyun ----
    async saveSettings() {
      try {
        const folderPath = this.settingsForm.weiyun_folder_str.split('/').map(s => s.trim()).filter(Boolean);
        await this.api('/api/settings', {
          method: 'PUT',
          body: JSON.stringify({
            default_agent_model: this.settingsForm.default_agent_model,
            llm_orchestrator: {
              provider: this.settingsForm.orch_provider,
              agy_effort: this.settingsForm.orch_agy_effort,
              fallback_to_custom: this.settingsForm.orch_fallback_to_custom,
              api_format: this.settingsForm.orch_api_format,
              base_url: this.settingsForm.orch_base_url,
              api_key: this.settingsForm.orch_api_key || undefined,
              model: this.settingsForm.orch_model,
              reasoning_effort: this.settingsForm.orch_reasoning_effort,
              max_tokens: this.settingsForm.orch_max_tokens || 16384,
            },
            default_video_strategy: {
              job_model: this.settingsForm.job_model,
              sec_model: this.settingsForm.sec_model,
            },
            cos: {
              secret_id: this.settingsForm.cos_secret_id,
              secret_key: this.settingsForm.cos_secret_key || undefined,
              region: this.settingsForm.cos_region,
              bucket: this.settingsForm.cos_bucket,
              prefix: this.settingsForm.cos_prefix,
              custom_domain: this.settingsForm.cos_custom_domain,
              public_read: this.settingsForm.cos_public_read,
              sign_expire_hours: this.settingsForm.cos_sign_expire_hours || 168,
            },
            weiyun: {
              folder_path: folderPath,
              extract_code: this.settingsForm.weiyun_code || 'chen',
              auto_upload: this.settingsForm.weiyun_auto_upload,
            },
            image_provider: {
              default_model: this.settingsForm.image_model,
              max_concurrency: this.settingsForm.image_concurrency,
              base_url: this.settingsForm.image_base_url,
              api_key: this.settingsForm.image_api_key || undefined,
            },
                video_provider: {
              base_url: this.settingsForm.video_base_url,
              api_key: this.settingsForm.video_api_key || undefined,
              models: this.settingsForm.video_models,
            },
          }),
        });
        this.notify('配置已保存并同步至工作台与 Antigravity Skill！');
        await this.loadSettings();
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async fetchCosBuckets() {
      this.loadingCosBuckets = true;
      this.cosTestResult = null;
      try {
        const res = await this.api('/api/settings/cos-buckets', {
          method: 'POST',
          body: JSON.stringify({
            secret_id: this.settingsForm.cos_secret_id || undefined,
            secret_key: this.settingsForm.cos_secret_key || undefined,
          }),
        });
        this.cosBuckets = res.buckets || [];
        if (this.cosBuckets.length === 0) {
          this.cosTestResult = { ok: false, message: '当前密钥名下暂未查到任何 COS 存储桶，请先在腾讯云控制台创建存储桶。' };
        } else {
          this.notify(`已拉取到 ${this.cosBuckets.length} 个可用存储桶，点击即可自动填入！`);
        }
      } catch (e) {
        this.cosTestResult = { ok: false, message: `❌ ${e.message}` };
        this.notify(e.message, 'error');
      } finally {
        this.loadingCosBuckets = false;
      }
    },

    applyCosBucket(b) {
      this.settingsForm.cos_bucket = b.bucket;
      this.settingsForm.cos_region = b.region;
      this.notify(`已填入 ${b.bucket} (${b.region})，请点击保存或测试连通`);
    },

    async testCosConnection() {
      this.testingCos = true;
      this.cosTestResult = null;
      try {
        const res = await this.api('/api/settings/test-cos', {
          method: 'POST',
          body: JSON.stringify({
            secret_id: this.settingsForm.cos_secret_id || undefined,
            secret_key: this.settingsForm.cos_secret_key || undefined,
            region: this.settingsForm.cos_region,
            bucket: this.settingsForm.cos_bucket,
            prefix: this.settingsForm.cos_prefix,
            custom_domain: this.settingsForm.cos_custom_domain,
            public_read: this.settingsForm.cos_public_read,
            sign_expire_hours: this.settingsForm.cos_sign_expire_hours,
          }),
        });
        this.cosTestResult = { ok: true, message: `✅ ${res.message} (${res.latency_ms}ms)` };
        this.notify('腾讯云 COS 连通正常！');
      } catch (e) {
        this.cosTestResult = { ok: false, message: `❌ ${e.message}` };
        this.notify(e.message, 'error');
      } finally {
        this.testingCos = false;
      }
    },

    async testCustomLLM() {
      this.testingCustomLLM = true;
      this.customLLMTestResult = null;
      try {
        const res = await this.api('/api/settings/test-custom-llm', {
          method: 'POST',
          body: JSON.stringify({
            api_format: this.settingsForm.orch_api_format,
            base_url: this.settingsForm.orch_base_url,
            api_key: this.settingsForm.orch_api_key || undefined,
            model: this.settingsForm.orch_model,
            reasoning_effort: this.settingsForm.orch_reasoning_effort,
          }),
        });
        const msg = `✅ 连通成功 (${res.latency_ms}ms) · 模型 ${res.model}${res.note || ''} · 回复：${res.reply}`;
        this.customLLMTestResult = { ok: true, message: msg };
        this.notify('自配大模型连通正常！');
      } catch (e) {
        this.customLLMTestResult = { ok: false, message: `❌ ${e.message}` };
        this.notify(e.message, 'error');
      } finally {
        this.testingCustomLLM = false;
      }
    },

    async testVideoModels() {
      try {
        const data = await this.api('/api/settings/test-video-models', { method: 'POST' });
        const list = (data.models || data.data || []).map(x => x.id || x.model || x.name).filter(Boolean);
        this.liveVideoModels = list;
        this.notify(`连通正常，发现 ${list.length} 个可用视频模型`);
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async saveVideoModelConfig() {
      const id = (this.newVideoModel.id || '').trim();
      if (!id) return this.notify('请填写模型 ID', 'error');
      try {
        const config = { ...this.newVideoModel };
        delete config.id;
        const res = await this.api(`/api/settings/video-models/${encodeURIComponent(id)}`, {
          method: 'PUT', body: JSON.stringify({ model_id: id, config }),
        });
        this.settingsForm.video_models = { ...(this.settingsForm.video_models || {}), [id]: res.config };
        this.newVideoModel = { id: '', billing: '按次计费', default_resolution: '720p', max_duration: 30, recommended_for: '' };
        await this.loadSettings();
        this.notify(`已保存视频模型配置：${id}`);
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async deleteVideoModelConfig(id) {
      if (!confirm(`确认删除视频模型配置「${id}」吗？`)) return;
      try {
        await this.api(`/api/settings/video-models/${encodeURIComponent(id)}`, { method: 'DELETE' });
        await this.loadSettings();
        this.notify(`已删除模型配置：${id}`);
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async checkWeiyunStatus() {
      try {
        this.weiyunStatus = await this.api('/api/weiyun/check', { method: 'POST' });
      } catch (e) { this.notify(e.message, 'error'); }
    },

    async startWeiyunQr() {
      this.weiyunQrLoading = true;
      try {
        this.weiyunStatus = await this.api('/api/weiyun/qr-login', { method: 'POST' });
        clearInterval(this.weiyunPollTimer);
        if (this.weiyunStatus.status === 'waiting_qr') {
          this.weiyunPollTimer = setInterval(async () => {
            const st = await this.api('/api/weiyun/status').catch(() => null);
            if (st) {
              this.weiyunStatus = st;
              if (st.status === 'logged_in' || st.status === 'expired' || st.status === 'error') {
                clearInterval(this.weiyunPollTimer);
                if (st.status === 'logged_in') this.notify('微云扫码登录成功，已持久保存！');
              }
            }
          }, 3000);
        }
      } catch (e) {
        this.notify(e.message, 'error');
      } finally {
        this.weiyunQrLoading = false;
      }
    },

    async updatePassword() {
      try {
        await this.api('/api/auth/password', { method: 'POST', body: JSON.stringify(this.pwdForm) });
        this.pwdForm = { old_password: '', new_password: '' };
        this.broadcastAuthChange();
        this.notify('当前账号的登录密码已更新');
      } catch (e) { this.notify(e.message, 'error'); }
    },

    // ---- Helpers ----
    copyText(text, msg = '已复制') {
      navigator.clipboard.writeText(text).then(() => this.notify(msg)).catch(() => this.notify('复制失败，请手动复制', 'error'));
    },
    copyWeiyun(wy) {
      const txt = `微云链接：${wy.share_url} 提取码：${wy.extract_code || 'chen'}`;
      this.copyText(txt, '已复制微云链接 + 提取码');
    },
    stageLabel(st) {
      return ({
        draft: '草稿待策划',
        plan_review: '① 待确认方案',
        anchor_review: '② 待确认首帧',
        storyboard_review: '③ 分镜图审核中',
        video_review: '④ 视频分段试看',
        final_ready: '⑤ 成片待归档',
        cos_done: '☁️ 已归档 COS',
        weiyun_done: '☁️ 已归档微云',
      })[st] || st;
    },
    stageBadgeClass(st) {
      if (st === 'cos_done' || st === 'weiyun_done') return 'bg-emerald-100 text-emerald-700';
      if (st === 'final_ready' || st === 'video_review') return 'bg-indigo-100 text-indigo-700';
      return 'bg-amber-100 text-amber-800';
    },
    formatTime(ts) {
      if (!ts) return '-';
      const d = new Date(ts * 1000);
      return `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,'0')}-${String(d.getDate()).padStart(2,'0')} ${String(d.getHours()).padStart(2,'0')}:${String(d.getMinutes()).padStart(2,'0')}`;
    },
    formatDuration(sec) {
      const s = Math.max(0, Math.floor(sec || 0));
      const m = Math.floor(s / 60);
      const r = s % 60;
      return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
    },
  },
}).mount('#app');
