---
layout: default
permalink: /blog/
title: blog
nav: true
nav_order: 1
pagination:
  enabled: true
  collection: posts
  permalink: /page/:num/
  per_page: 5
  sort_field: date
  sort_reverse: true
  trail:
    before: 1 # The number of links before the current page
    after: 3 # The number of links after the current page
---

<div class="post">

{% assign blog_name_size = site.blog_name | size %}
{% assign blog_description_size = site.blog_description | size %}

{% if blog_name_size > 0 or blog_description_size > 0 %}

  <div class="header-bar">
    <h1>{{ site.blog_name }}</h1>
    <h2>{{ site.blog_description }}</h2>
  </div>
  {% endif %}

{% if site.display_tags and site.display_tags.size > 0 or site.display_categories and site.display_categories.size > 0 %}

  <div class="tag-category-list">
    <ul class="p-0 m-0">
      {% for tag in site.display_tags %}
        <li>
          <i class="fa-solid fa-hashtag fa-sm"></i> <a href="{{ tag | slugify | prepend: '/blog/tag/' | relative_url }}">{{ tag }}</a>
        </li>
        {% unless forloop.last %}
          <p>&bull;</p>
        {% endunless %}
      {% endfor %}
      {% if site.display_categories.size > 0 and site.display_tags.size > 0 %}
        <p>&bull;</p>
      {% endif %}
      {% for category in site.display_categories %}
        <li>
          <i class="fa-solid fa-tag fa-sm"></i> <a href="{{ category | slugify | prepend: '/blog/category/' | relative_url }}">{{ category }}</a>
        </li>
        {% unless forloop.last %}
          <p>&bull;</p>
        {% endunless %}
      {% endfor %}
    </ul>
  </div>
  {% endif %}

<h3 class="kv-group"><span class="kv-group-num">01</span> 模型基础 <span class="kv-group-en">Foundations</span></h3>
<div class="kv-entries">
  <a class="kv-entry tech-card" href="{{ '/blog/transformer/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-brain" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>Transformer</strong>
      <span>Transformer 基础架构</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
  <a class="kv-entry tech-card" href="{{ '/blog/tokenization/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-scissors" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>Tokenization</strong>
      <span>分词</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
  <a class="kv-entry tech-card" href="{{ '/blog/scaling-laws/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-chart-line" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>Scaling Laws</strong>
      <span>缩放定律</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
  <a class="kv-entry tech-card" href="{{ '/blog/ssm/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-wave-sine" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>State Space Models</strong>
      <span>状态空间模型与线性注意力</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
  <a class="kv-entry tech-card" href="{{ '/blog/long-context/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-ruler" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>Long Context</strong>
      <span>长上下文</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
</div>

<h3 class="kv-group"><span class="kv-group-num">02</span> 训练与优化 <span class="kv-group-en">Training</span></h3>
<div class="kv-entries">
  <a class="kv-entry tech-card" href="{{ '/blog/optimization/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-trending-down" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>Optimization</strong>
      <span>深度学习优化</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
  <a class="kv-entry tech-card" href="{{ '/blog/llm-rl/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-target-arrow" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>RL for LLMs</strong>
      <span>大模型强化学习</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
  <a class="kv-entry tech-card" href="{{ '/blog/recursive-self-improvement/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-refresh" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>Recursive Self-Improvement</strong>
      <span>递归自我改进</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
</div>

<h3 class="kv-group"><span class="kv-group-num">03</span> 效率与部署 <span class="kv-group-en">Efficiency</span></h3>
<div class="kv-entries">
  <a class="kv-entry tech-card" href="{{ '/blog/moe/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-affiliate" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>Mixture of Experts</strong>
      <span>混合专家模型</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
  <a class="kv-entry tech-card" href="{{ '/blog/distillation/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-flask" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>Distillation</strong>
      <span>知识蒸馏</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
  <a class="kv-entry tech-card" href="{{ '/blog/llm-inference/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-bolt" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>LLM Inference</strong>
      <span>大模型推理加速</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
</div>

<h3 class="kv-group"><span class="kv-group-num">04</span> 生成模型 <span class="kv-group-en">Generative Models</span></h3>
<div class="kv-entries">
  <a class="kv-entry tech-card" href="{{ '/blog/diffusion/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-chart-dots-3" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>Diffusion Model</strong>
      <span>扩散模型</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
  <a class="kv-entry tech-card" href="{{ '/blog/video-generation/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-movie" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>Video Generation</strong>
      <span>视频生成</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
  <a class="kv-entry tech-card" href="{{ '/blog/video-lora-edit/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-wand" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>Video LoRA Edit</strong>
      <span>视频 LoRA 编辑</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
</div>

<h3 class="kv-group"><span class="kv-group-num">05</span> 可解释与隐私 <span class="kv-group-en">Trust</span></h3>
<div class="kv-entries">
  <a class="kv-entry tech-card" href="{{ '/blog/interpretability/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-microscope" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>Interpretability</strong>
      <span>机制可解释性</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
  <a class="kv-entry tech-card" href="{{ '/blog/differential-privacy/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-shield-lock" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>Differential Privacy</strong>
      <span>差分隐私</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
</div>

<h3 class="kv-group"><span class="kv-group-num">06</span> 公式推导 <span class="kv-group-en">Derivations</span></h3>
<div class="kv-entries">
  <a class="kv-entry tech-card" href="{{ '/blog/derivations/ddpm/' | relative_url }}">
    <span class="kv-entry-icon"><i class="ti ti-math-function" aria-hidden="true"></i></span>
    <span class="kv-entry-text">
      <strong>DDPM</strong>
      <span>前向加噪、后验、变分下界与 ε 预测的完整推导</span>
    </span>
    <i class="ti ti-arrow-right" aria-hidden="true"></i>
  </a>
</div>

{% assign featured_posts = site.posts | where: "featured", "true" %}
{% if featured_posts.size > 0 %}
<br>

<div class="container featured-posts">
{% assign is_even = featured_posts.size | modulo: 2 %}
<div class="row row-cols-{% if featured_posts.size <= 2 or is_even == 0 %}2{% else %}3{% endif %}">
{% for post in featured_posts %}
<div class="col mb-4">
<a href="{{ post.url | relative_url }}">
<div class="card hoverable">
<div class="row g-0">
<div class="col-md-12">
<div class="card-body">
<div class="float-right">
<i class="fa-solid fa-thumbtack fa-xs"></i>
</div>
<h3 class="card-title text-lowercase">{{ post.title }}</h3>
<p class="card-text">{{ post.description }}</p>

                    {% if post.external_source == blank %}
                      {% assign read_time = post.content | number_of_words | divided_by: 180 | plus: 1 %}
                    {% else %}
                      {% assign read_time = post.feed_content | strip_html | number_of_words | divided_by: 180 | plus: 1 %}
                    {% endif %}
                    {% assign year = post.date | date: "%Y" %}

                    <p class="post-meta">
                      {{ read_time }} min read &nbsp; &middot; &nbsp;
                      <a href="{{ year | prepend: '/blog/' | prepend: site.baseurl}}">
                        <i class="fa-solid fa-calendar fa-sm"></i> {{ year }} </a>
                    </p>
                  </div>
                </div>
              </div>
            </div>
          </a>
        </div>
      {% endfor %}
      </div>
    </div>
    <hr>

{% endif %}

  <ul class="post-list">

    {% if page.pagination.enabled %}
      {% assign postlist = paginator.posts %}
    {% else %}
      {% assign postlist = site.posts %}
    {% endif %}

    {% for post in postlist %}

    {% if post.external_source == blank %}
      {% assign read_time = post.content | number_of_words | divided_by: 180 | plus: 1 %}
    {% else %}
      {% assign read_time = post.feed_content | strip_html | number_of_words | divided_by: 180 | plus: 1 %}
    {% endif %}
    {% assign year = post.date | date: "%Y" %}
    {% assign tags = post.tags | join: "" %}
    {% assign categories = post.categories | join: "" %}

    <li>

{% if post.thumbnail %}

<div class="row">
          <div class="col-sm-9">
{% endif %}
        <h3>
        {% if post.redirect == blank %}
          <a class="post-title" href="{{ post.url | relative_url }}">{{ post.title }}</a>
        {% elsif post.redirect contains '://' %}
          <a class="post-title" href="{{ post.redirect }}" target="_blank">{{ post.title }}</a>
          <svg width="2rem" height="2rem" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg">
            <path d="M17 13.5v6H5v-12h6m3-3h6v6m0-6-9 9" class="icon_svg-stroke" stroke="#999" stroke-width="1.5" fill="none" fill-rule="evenodd" stroke-linecap="round" stroke-linejoin="round"></path>
          </svg>
        {% else %}
          <a class="post-title" href="{{ post.redirect | relative_url }}">{{ post.title }}</a>
        {% endif %}
      </h3>
      <p>{{ post.description }}</p>
      <p class="post-meta">
        {{ read_time }} min read &nbsp; &middot; &nbsp;
        {{ post.date | date: '%B %d, %Y' }}
        {% if post.external_source %}
        &nbsp; &middot; &nbsp; {{ post.external_source }}
        {% endif %}
      </p>
      <p class="post-tags">
        <a href="{{ year | prepend: '/blog/' | prepend: site.baseurl}}">
          <i class="fa-solid fa-calendar fa-sm"></i> {{ year }} </a>

          {% if tags != "" %}
          &nbsp; &middot; &nbsp;
            {% for tag in post.tags %}
            <a href="{{ tag | slugify | prepend: '/blog/tag/' | prepend: site.baseurl}}">
              <i class="fa-solid fa-hashtag fa-sm"></i> {{ tag }}</a>
              {% unless forloop.last %}
                &nbsp;
              {% endunless %}
              {% endfor %}
          {% endif %}

          {% if categories != "" %}
          &nbsp; &middot; &nbsp;
            {% for category in post.categories %}
            <a href="{{ category | slugify | prepend: '/blog/category/' | prepend: site.baseurl}}">
              <i class="fa-solid fa-tag fa-sm"></i> {{ category }}</a>
              {% unless forloop.last %}
                &nbsp;
              {% endunless %}
              {% endfor %}
          {% endif %}
    </p>

{% if post.thumbnail %}

</div>

  <div class="col-sm-3">
    <img class="card-img" src="{{post.thumbnail | relative_url}}" style="object-fit: cover; height: 90%" alt="image">
  </div>
</div>
{% endif %}
    </li>

    {% endfor %}

  </ul>

{% if page.pagination.enabled %}
{% include pagination.liquid %}
{% endif %}

</div>
