source "https://rubygems.org"

gem "jekyll-sitemap"
gem 'jekyll-feed'

# Liquid 4 needs bigdecimal, which is not a default gem from Ruby 3.4 on
# (Netlify's build image) and is no longer pulled in by other gems
gem "bigdecimal"

group :jekyll_plugins do
  # (other jekyll plugins)
  gem 'jekyll_picture_tag', '~> 2.0'
end